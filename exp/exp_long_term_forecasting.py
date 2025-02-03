from data_provider.data_factory import *
from exp.exp_basic import *
from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import calculate_metrics
import torch
from datetime import datetime
import torch.nn as nn
from torch import optim
import os, time, warnings, gc
import pandas as pd
import numpy as np
from tqdm import tqdm
from utils.tools import align_predictions
from utils.distillationLoss import DistillationLoss
import wandb
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

warnings.filterwarnings('ignore')

class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)
        self.log(f"\nExperiment begins at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
    @property
    def log_file(self): return 'results.txt'
        
    def log(self, msg, verbose=True):
        if verbose: print(msg)
        with open(
                os.path.join(self.output_folder, self.log_file), 'a'
            ) as output_file:
            output_file.write(msg+'\n')

    def _select_optimizer(self):
        if self.args.model == 'CALF':
            param_dict = [
                {"params": [p for n, p in self.model.named_parameters() if p.requires_grad and '_proj' in n], "lr": 1e-4},
                {"params": [p for n, p in self.model.named_parameters() if p.requires_grad and '_proj' not in n], "lr": self.args.learning_rate}
            ]
            model_optim = optim.Adam([param_dict[1]], lr=self.args.learning_rate)
            loss_optim = optim.Adam([param_dict[0]], lr=self.args.learning_rate)
            return model_optim, loss_optim
        else:
            model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
            return model_optim

    def _select_criterion(self):
        if self.args.model == 'CALF':
            criterion = DistillationLoss(
                self.args.distill_loss, 
                self.args.logits_loss, 
                self.args.task_loss, 
                self.args.task_name, 
                self.args.feature_w, 
                self.args.logits_w, 
                self.args.task_w,
                self.args.features, 
                self.args.pred_len
            )
        elif self.args.model == 'OFA':
            criterion = nn.L1Loss()
        else: criterion = nn.MSELoss()
        
        return criterion
    
    def _select_lr_scheduler(self, optimizer):
        if self.args.model in ['CALF', 'OFA']:
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.args.tmax, 
                eta_min=1e-8, verbose=True
            )
        else:
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, patience=1, factor=0.1, 
                verbose=True, min_lr=5e-6
            )

    def vali(self, vali_loader, criterion,epoch):
        total_loss = []
        set_name=self.args.data_path

        if self.args.model == 'CALF':
            self.model.in_layer.eval()
            self.model.out_layer.eval()
            self.model.time_proj.eval()
            self.model.text_proj.eval()
            
            criterion = nn.MSELoss()
        elif self.args.model == 'OFA':
            self.model.in_layer.eval()
            self.model.out_layer.eval()
        else:
            self.model.eval()
        f_dim = -1 if self.args.features == 'MS' else 0
        
        progress_bar =tqdm(
            vali_loader, desc=f'Validation', 
            disable=self.args.disable_progress
        )
        all_preds, all_trues = [], []

        with torch.no_grad():
            for (batch_x, batch_y, batch_x_mark, batch_y_mark) in progress_bar:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                
                if self.args.model == 'CALF':
                    outputs = self.model(batch_x)['outputs_time']
                elif self.args.model == 'OFA':
                    outputs = self.model(batch_x)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    if self.args.output_attention:
                        outputs = outputs[0]
                    
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()
                

                

                loss = criterion(pred, true)
                total_loss.append(loss)
                pred2 = outputs.detach().cpu().numpy()
                true2 = batch_y.detach().cpu().numpy()
                all_preds.append(outputs.detach().cpu().numpy())
                all_trues.append(batch_y.detach().cpu().numpy())

        # Compute aggregated metrics
        all_preds = np.concatenate(all_preds, axis=0)
        all_trues = np.concatenate(all_trues, axis=0)
        mae, rmse, rmsle, smape, time_lag, mard = calculate_metrics(all_preds, all_trues,self.args.seq_len,self.args.pred_len)
        '''wandb.log({
            f"{set_name}/epoch_loss": np.mean(total_loss),
            f"{set_name}/rmse": rmse,
            f"{set_name}/mae": mae
        }, step=epoch)'''

        # Optionally log a single plot per epoch
        #self.log_glucose_prediction(wandb, all_trues, all_preds, set_name, epoch, log_plot=True)


                
        total_loss = np.average(total_loss)
        
        if self.args.model == 'CALF':
            self.model.in_layer.train()
            self.model.out_layer.train()
            self.model.time_proj.train()
            self.model.text_proj.train()
        elif self.args.model == 'OFA':
            self.model.in_layer.train()
            self.model.out_layer.train()
        else: 
            self.model.train()
            
        return total_loss

    def train(self):
        if self.args.percent == 0:
            print('Zero shot learning, no need to train')
            return
        set_name=self.args.data_path+self.args.model+self.args.uniqueID
        _, train_loader = self.get_data(flag='train')
        _, vali_loader = self.get_data(flag='val')

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(
            self.output_folder, 
            patience=self.args.patience, verbose=True,
            best_model_name=self.best_model_name
        )

        if self.args.model == 'CALF':
            model_optim, loss_optim = self._select_optimizer()
        else: model_optim = self._select_optimizer()
            
        criterion = self._select_criterion()
        lr_scheduler = self._select_lr_scheduler(model_optim)
        '''if self.args.wandb_project:
            wandb.init(
                project=self.args.wandb_project,
                name=set_name,
                config=vars(self.args),
                save_code=True,
        )
        wandb.watch(self.model, log='all')'''
        f_dim = -1 if self.args.features == 'MS' else 0
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                if self.args.model == 'CALF': 
                    loss_optim.zero_grad()
                
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat(
                    [batch_y[:, :self.args.label_len, :], dec_inp], dim=1
                ).float().to(self.device)

                if self.args.model in ['CALF', 'OFA']:
                    outputs = self.model(batch_x)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    if self.args.output_attention:
                        outputs = outputs[0]
                        
                # only CALF model has dictionary output
                if self.args.model != 'CALF':
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                loss = criterion(outputs, batch_y)
                train_loss.append(loss.item())
                # only CALF model has dictionary output

                if (i + 1) % 1000 == 0:
                    pred = outputs.detach().cpu().numpy()
                    true = batch_y.detach().cpu().numpy()
                    mae, rmse, rmsle, smape, time_lag, mard = calculate_metrics(pred, true,self.args.seq_len,self.args.pred_len)

                    '''wandb.log({
                        f"{set_name}/batch_loss": loss.item(),
                        f"{set_name}/batch_rmse": rmse,
                        f"{set_name}/batch_mae": mae,
                        f"{set_name}/batch_smape": smape,
                    }, step=epoch * train_steps + i)'''

                    speed = (time.time() - time_now) / (i + 1)
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print(f"Epoch {epoch + 1}, Batch {i + 1}/{train_steps} - Loss: {loss.item():.5g}, Speed: {speed:.4g}s/iter, ETA: {left_time:.4g}s")

                # Backward pass and optimization
                loss.backward()
                model_optim.step()
                if self.args.model == "CALF":
                    loss_optim.step()

            train_loss_avg = np.mean(train_loss)
            val_loss = self.vali(vali_loader, criterion, epoch)

            '''wandb.log({
                f"{set_name}/train_loss": train_loss_avg,
                f"{set_name}/validation_loss": val_loss,
                f"{set_name}/epoch_time": time.time() - epoch_time,
            }, step=epoch + 1)'''

            print(f"Epoch {epoch + 1} - Train Loss: {train_loss_avg:.5g}, Validation Loss: {val_loss:.5g}")

            # Early stopping
            early_stopping(val_loss, self.model)
            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break

            lr_scheduler.step(val_loss)
            gc.collect()

        time_per_epoch = (time.time() - time_now) / (epoch + 1)
        print(f"\nTraining completed in {time_per_epoch:.4g}s per epoch.")
        gc.collect()

        self.profile(time_per_epoch)
        self.load_best_model()
        return self.model
    def log_glucose_prediction(self, wandb, y, true_y, set_name, step, log_plot=True):
        """
        Log glucose prediction results to Weights & Biases with metrics and an optional plot.
        
        Args:
            wandb: Weights & Biases instance
            y: Predicted values (torch.Tensor or numpy array)
            true_y: Ground truth values (torch.Tensor or numpy array)
            set_name: Dataset name (e.g., 'validation', 'test')
            step: Current step or epoch
            log_plot: Whether to log a plot (default: True)
        """
        # Convert tensors to numpy arrays if needed
        if isinstance(y, torch.Tensor):
            y = y.detach().cpu().numpy()
        if isinstance(true_y, torch.Tensor):
            true_y = true_y.detach().cpu().numpy()

        # Flatten and squeeze arrays for proper alignment
        y = np.squeeze(y)
        true_y = np.squeeze(true_y)
        # Calculate metrics
        mae, rmse, rmsle, smape, time_lag, mard = calculate_metrics(y, true_y,self.args.seq_len,self.args.pred_len)

        # Log metrics to Weights & Biases
        '''wandb.log({
            f"{set_name}/RMSE": rmse,
            f"{set_name}/MAE": mae,
            f"{set_name}/SMAPE": smape,
        }, step=step)'''

        # Exit if no plot is needed
        if not log_plot:
            return

        # Plotting the last 288 data points or the available range
        points_to_plot = 100
        print(len(y))
        y=y[-points_to_plot:].flatten()
        true_y=true_y[-points_to_plot:].flatten()

        plt.figure(figsize=(10, 5))
        plt.plot(y, label='Predicted', color='orange', linewidth=1)
        plt.plot(true_y, label='Ground Truth', color='blue', linewidth=1)
        
        plt.xlabel('Time (hours)')
        plt.ylabel('CGM (mg/dL)')
        plt.title(
            f"{self.args.pred_len}-Step Prediction\n"
            f"RMSE: {rmse:.2f} mg/dL, MAE: {mae:.2f} mg/dL, mard: {mard:.2f} %, time_lag: {time_lag:.2f} %"
        )
        plt.legend()

        # Log the plot as an image to Weights & Biases
        #wandb.log({f"{set_name}/Glucose_Prediction_Plot": wandb.Image(plt)}, step=step)
        plt.close()

    def log_glucose_prediction2(self, wandb, y, true_y, set_name, step):
        # Convert tensors to numpy arrays
        if isinstance(y, torch.Tensor):
            y = y.detach().cpu().numpy()
        if isinstance(true_y, torch.Tensor):
            true_y = true_y.detach().cpu().numpy()
        # Extract last value along the second dimension
        preds = y[:, -1, :].flatten()  # Extract and flatten the last value
        trues = true_y[:, -1, :].flatten()  # Same for true values

        mae, rmse, rmsle, smape, time_lag, mard = calculate_metrics(y, true_y,self.args.seq_len,self.args.pred_len)

        plt.figure(figsize=(10, 6))
        plt.plot(preds, label='Prediction', color='blue')
        plt.plot(trues, label='True', color='orange')
        plt.title(f'Predictions vs. Truths RMSE: {rmse:.2f} mg/dL, MAE: {mae:.2f} mg/dL, mard: {mard:.2f} %')
        plt.xlabel('Time Steps')
        plt.ylabel('Glucose Level')
        plt.legend()
        plt.grid(True)
        # Log the plot as an image
        wandb.log({f"{set_name}/glucose_predict": wandb.Image(plt)})
        plt.close()
    def profile(self, time_per_epoch):
        # add if p.requires_grad to count only trainable parameters
        total_params = sum(p.numel() for p in self.model.parameters()) 
        self.log(f"Model parameters: {total_params}")
        
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**2
        # Get the current memory allocated by PyTorch on the GPU
        allocated_memory = torch.cuda.memory_allocated(0) / 1024**2
        # Get the maximum memory allocated by PyTorch on the GPU
        max_allocated_memory = torch.cuda.max_memory_allocated(0) / 1024**2

        print(f"Total memory: {total_memory:.1f} MB")
        print(f"Allocated memory: {allocated_memory:.1f} MB")
        print(f"Max allocated memory: {max_allocated_memory:.1f} MB")
        # print(torch.cuda.memory_summary())
        
        self.log(f"Time per epoch: {time_per_epoch:.1f} sec.")
        self.log(f"Memory usage: Available {total_memory:.1f} MB, Allocated {allocated_memory:.1f} MB, Max allocated {max_allocated_memory:.1f} MB\n")
    
    def test(
        self, load_model:bool=True, flag='test', 
        evaluate=True, dump_output=True, 
        remove_negative=True
    ):
        test_data, test_loader = self.get_data('test')
        set_name=flag+self.args.data_path+self.args.model+self.args.uniqueID
        '''if self.args.wandb_project:
            wandb.init(
                project=self.args.wandb_project,
                name=set_name,
                config=vars(self.args),
                save_code=True,
        )'''
        # percent 0 is for zero-shot learning, no need to load model
        if (load_model or self.args.test) and self.args.percent > 0:
            self.load_best_model()
        else:
            print('No need to load model')
            
        disable_progress = self.args.disable_progress
        self.evaluate_per_patient(test_loader, self.model, self.device, self.args.pred_len, disable_progress)

        preds = []
        trues = []
        f_dim = -1 if self.args.features == 'MS' else 0

        self.model.eval()
        '''with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(
                enumerate(test_loader), desc="Running inference",
                total=len(test_loader), disable=disable_progress
            ):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                
                if self.args.model == 'CALF':
                    outputs = self.model(batch_x)
                    outputs = outputs['outputs_time']
                elif self.args.model == 'OFA':
                    outputs = self.model(batch_x)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    
                    if self.args.output_attention: outputs = outputs[0]

                outputs = outputs[:, -self.args.pred_len:, f_dim:].detach().cpu().numpy()
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].detach().cpu().numpy()
                #mae, rmse, rmsle, smape, time_lag, mard = calculate_metrics(outputs, batch_y)
                #mse = rmse ** 2
                preds.append(outputs)
                trues.append(batch_y)

        # this line handles different size of batch. E.g. last batch can be < batch_size.
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        data_name = self.args.data_path.split('.')[0]

        print('Preds and Trues shape:', preds.shape, trues.shape)
        if evaluate:
            # calculate evaluations
            mae, rmse, rmsle, smape, time_lag, mard = calculate_metrics(preds, trues)
            mse = rmse ** 2
            
            # dump results in the global file
            with open(f"{data_name}_result_long_term_forecast_mard2.txt", 'a') as f:
                f.write(data_name + " " + self.setting + "  " + flag + "\n")
                f.write(f'mae:{mae:.5g}, rmse:{rmse:.5g}, mse:{mse:.5g}, mard: {mard:.5g}, timelag: {time_lag:.5g}\n\n')

            # dump results in the respective result folder
        self.log(f'{flag} -- mae:{mae:.5g}, rmse:{rmse:.5g}, mse:{mse:.5g}, mard: {mard:.5g}, timelag: {time_lag:.5g}')
       
        preds2=preds[-100:]
        trues2=trues[-100:]        
        
        #self.log_glucose_prediction2(wandb, preds2, trues2,set_name,i )
        
        # inverse transform and remove negatives
        print("Upscaling data and removing negatives...")'''
    
        '''for i in range(preds.shape[0]):
            # date = test_data.index.loc[i, 'date']
            
            scaler = test_data.scaler[i]
            print( preds[i].shape)

            preds[i] = test_data.inverse_transform(scaler, preds[i])
            trues[i] = test_data.inverse_transform(scaler, trues[i])'''
    
        '''if remove_negative:
            print("Removing negatives...")
            preds[preds<0] = 0
        print('Trues ', trues)
        print('Preds ', preds)'''
        
        '''if evaluate:
            # calculate evaluations
            mae, rmse, rmsle, smape, time_lag, mard = calculate_metrics(preds, trues)
            mse = rmse ** 2
            
            # dump results in the global file
            with open(f"{data_name}_result_long_term_forecast_mard2.txt", 'a') as f:
                f.write(data_name + " " + self.setting + "  " + flag + "\n")
                f.write(f'mae:{mae:.5g}, rmse:{rmse:.5g}, mse:{mse:.5g}, mard {mard:0.5g}, time_lag {time_lag:0.5g}\n\n')

            # dump results in the respective result folder
            self.log(f'{flag} -- mae:{mae:.5g}, rmse:{rmse:.5g}, mse:{mse:.5g}, mard: {mard:.5g}, timelag: {time_lag:.5g}\n')
                
        if dump_output:
            # get ground truth
            print('*******')    

            target, time_col = test_data.target, test_data.time_col
            print(target)
            selected_columns = [time_col]
            
            if type(test_data) == MultiTimeSeries: 
                selected_columns.append(test_data.group_id)
            
            if type(target) == list: selected_columns += target
            else: selected_columns.append(target)
            print('*******')    

            filepath = os.path.join(self.args.root_path, self.args.data_path)
            ground_truth = pd.read_csv(filepath)[selected_columns]
            
            if ground_truth[test_data.time_col].dtype == 'object':
                ground_truth[test_data.time_col] = pd.to_datetime(ground_truth[test_data.time_col])
            
            # output prediction into a csv file
        
            merged = align_predictions(
                ground_truth, preds, test_data, 
                remove_negative=True, upscale=False, 
                disable_progress=self.args.disable_progress
            )
            
            print('a*******')    
            result_df = pd.DataFrame({
                'true_values': trues,  # Flatten the true values array
                'predicted_values': preds # Flatten the predicted values array
            })
            
            # Save to CSV file
            result_df.round(4).to_csv(
                os.path.join(self.output_folder, f'{flag}.csv'), 
                index=False
            )'''
        gc.collect()
    
    def evaluate_per_patient(self, test_loader, model, device, pred_len, disable_progress):
        model.eval()
        preds = []
        trues = []
        tlags = []

        patient_ids = []
        f_dim = -1 if self.args.features == 'MS' else 0


        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, patient_id_x, patient_id_y) in tqdm(
                enumerate(test_loader), desc="Running inference", total=len(test_loader), disable=disable_progress
            ):
                batch_x = batch_x.float().to(device)
                batch_y = batch_y.float().to(device)
                batch_x_mark = batch_x_mark.float().to(device)
                batch_y_mark = batch_y_mark.float().to(device)

                #Decoder input
                '''dec_inp = torch.zeros_like(batch_y[:, -pred_len:, :]).float().to(device)
                dec_inp = torch.cat([batch_y[:, :pred_len, :], dec_inp], dim=1).float().to(device)'''
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                
                # Forward pass
                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                outputs = outputs[:, -self.args.pred_len:, f_dim:].detach().cpu().numpy()
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].detach().cpu().numpy()
                batch_pid = patient_id_y[:,-self.args.pred_len:].cpu().numpy()

                # Append to lists
                preds.append(outputs)
                trues.append(batch_y)
                patient_ids.append(batch_pid)

        # Flatten patient IDs to handle properly
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
      
        print(preds.shape)
        print(trues.shape)
        mae, rmse, rmsle, smape, time_lag, mard = calculate_metrics(trues[:,:,:],preds[:,:,:] ,self.args.seq_len,self.args.pred_len)

        #dump results in the respective result folder
        self.log(f'-- Mean MAE: {mae:.5g}')
        self.log(f'-- Mean RMSE: {rmse:.5g}')
        self.log(f' -- Mean RMSLE: {rmsle:.5g}')
        self.log(f' -- Mean SMAPE: {smape:.5g}')
        self.log(f' -- Mean Time Lag: {time_lag:.5g}')
        self.log(f' -- Mean MARD: {mard:.5g}')
        print(preds.shape)
        print(trues.shape)

        patient_ids = np.concatenate(patient_ids, axis=0)



        #Get unique patient IDs and process metrics
        unique_patient_ids = np.unique(patient_ids)
        print(unique_patient_ids)
        patient_metrics = []
        unique_patient_ids = np.unique(patient_ids)
        print("Unique Patient IDs:", unique_patient_ids)

        

        for pid in unique_patient_ids:
            #Find indices for the current patient ID
            pid_indices = np.where(patient_ids == pid)[0]
            print(pid_indices)

            # Get the first and last index of the occurrences
            start_idx = pid_indices[0]+self.args.pred_len  # First occurrence index
            end_idx = pid_indices[-1]-self.args.pred_len   # Last occurrence index

            print(f"Start index: {start_idx}, End index: {end_idx}")

            # Now, you can use the indices to extract predictions and true values for that patient
            pid_preds = preds[start_idx:end_idx+1, :, :]
            pid_trues = trues[start_idx:end_idx+1, :, :]
            print(pid_trues.shape)
            # Check if all the patient IDs in the range are the same
              # Check for patient ID transitions
            transition_indices = np.where(np.diff(patient_ids[start_idx:end_idx + 1]) != 0)[0] + start_idx
            if len(transition_indices) > 0:
                print(f"Patient ID transitions found at indices: {transition_indices}")
                
                # To find the non-matching indices:
                for idx in transition_indices:
                    print(f"Mismatch detected at index {idx}: {patient_ids[idx]} (next: {patient_ids[idx + 1]})")
            else:
                print(f"All indices from {start_idx} to {end_idx} correspond to the same patient ID: {pid}")
            mae, rmse, rmsle, smape, time_lag, mard = calculate_metrics(pid_trues,pid_preds ,self.args.seq_len,self.args.pred_len)
            tg=self.args.pred_len*5-time_lag
            patient_metrics.append((pid, mae, rmse, rmsle, smape, time_lag,tg,mard))

        patient_metrics = np.array(patient_metrics) 
        # Find the patient with the lowest RMSE
        min_rmse_idx = np.argmin(patient_metrics[:, 2])  # RMSE is at index 2
        best_pid = patient_metrics[min_rmse_idx, 0]
        best_rmse = patient_metrics[min_rmse_idx, 2]
        best_mae = patient_metrics[min_rmse_idx, 1]
        best_mard=patient_metrics[min_rmse_idx, 6]

        data_name = self.args.data_path.split('.')[0]

        # Extract the true and predicted values for that patient
        '''best_pid_indices = np.where(patient_ids == 563)[0]

        flattened_preds =  preds[best_pid_indices, :, :]
        flattened_trues = trues[best_pid_indices, :, :]
        # Create a DataFrame
        df = pd.DataFrame({
            'Prediction': flattened_preds,
            'True Value': flattened_trues
        })
        best_mae, best_rmse, _, _, _, best_mard = calculate_metrics(flattened_trues,flattened_preds ,self.args.seq_len,self.args.pred_len)'''

        # Save to a CSV file
        '''output_file = f"{data_name}_{self.args.model}_{self.args.pred_len}_{self.args.seq_len}_patient_{563}_predictions_and_trues.csv"
        df.to_csv(output_file, index=False)
        print(f"Saved predictions and true values to {output_file}.")

        best_pid_preds = preds[best_pid_indices[0]:best_pid_indices[0]+200, :, :]
        best_pid_trues = trues[best_pid_indices[0]:best_pid_indices[0]+200, :, :]
        print(f'best pid_{best_pid_trues.shape}')
        best_mae, best_rmse, _, _, _, best_mard = calculate_metrics(best_pid_trues,best_pid_preds ,self.args.seq_len,self.args.pred_len)

        best_pid_preds=best_pid_preds[:200,-1]
        best_pid_trues=best_pid_trues[:200,-1]
        print(f'best pid_{best_pid_trues.shape}')

        # Plot the true vs predicted values for the patient with the lowest RMSE
        plt.figure(figsize=(10, 6))
        plt.plot(best_pid_trues.flatten(), label='True', color='blue')
        plt.plot(best_pid_preds.flatten(), label='Predicted', color='red')
        plt.title(f"Patient {best_pid} - RMSE: {best_rmse:.2f} MAE:{best_mae:.2f} MARD: {best_mard:.2f}")
        plt.xlabel("Time Step")
        plt.ylabel("Blood Glucose Level")
        plt.legend()
        plt.show()
        plot_filename = f"{data_name}_{self.args.model}_{self.args.pred_len}_{self.args.seq_len}_patient_{best_pid_indices[0]}_{best_pid}_RMSE_{best_rmse:.2f}.png"
        #plt.savefig(plot_filename)'''


        mean_metrics = np.mean(patient_metrics[:, 1:], axis=0)  
        std_metrics = np.std(patient_metrics[:, 1:], axis=0)  

        mean_mae, mean_rmse, mean_rmsle, mean_smape, mean_time_lag,mean_tg, mean_mard = mean_metrics
        std_mae, std_rmse, std_rmsle, std_smape, std_time_lag, std_tg, std_mard = std_metrics

        #dump results in the respective result folder
        self.log(f'-- Mean MAE: {mean_mae:.5g}, Std MAE: {std_mae:.5g}')
        self.log(f'-- Mean RMSE: {mean_rmse:.5g}, Std RMSE: {std_rmse:.5g}')
        self.log(f' -- Mean RMSLE: {mean_rmsle:.5g}, Std RMSLE: {std_rmsle:.5g}')
        self.log(f' -- Mean SMAPE: {mean_smape:.5g}, Std SMAPE: {std_smape:.5g}')
        self.log(f' -- Mean Time Lag: {mean_time_lag:.5g}, Std Time Lag: {std_time_lag:.5g}')
        self.log(f' -- Mean Temporal Gain: {mean_tg:.5g}, Std Mean Temporal Gain: {std_tg:.5g}')
        self.log(f' -- Mean MARD: {mean_mard:.5g}, Std MARD: {std_mard:.5g}')
        #dump results in the global file
        with open(f"{data_name}_result_long_term_forecast_timelagnew2.txt", 'a') as f:
            f.write(data_name + " " + self.setting + "  " + 'test'+ "\n")
            f.write(f'Mean MAE: {mean_mae:.5g}, Std MAE: {std_mae:.5g}\n')
            f.write(f'Mean RMSE: {mean_rmse:.5g}, Std RMSE: {std_rmse:.5g}\n')
            f.write(f'Mean RMSLE: {mean_rmsle:.5g}, Std RMSLE: {std_rmsle:.5g}\n')
            f.write(f'Mean SMAPE: {mean_smape:.5g}, Std SMAPE: {std_smape:.5g}\n')
            f.write(f'Mean Time Lag: {mean_time_lag:.5g}, Std Time Lag: {std_time_lag:.5g}\n')
            f.write(f'Mean Temporal Gain: {mean_tg:.5g}, Std Mean Temporal Gain: {std_tg:.5g}\n')
            f.write(f'Mean MARD: {mean_mard:.5g}, Std MARD: {std_mard:.5g}\n\n')
