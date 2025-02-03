import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from utils.timefeatures import time_features
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

def fill_missing_timesteps(df, time_col, freq, set_type):
    df[time_col] = pd.to_datetime(df[time_col])
    #df.sort_values(by=time_col, inplace=True)
    
    first_timestep = df[time_col].iloc[0]
    last_timestep = df[time_col].iloc[-1]
    
    if freq == 'd': # days
        duration =(last_timestep - first_timestep).days
    elif freq == 'h': # hours
        duration =(last_timestep - first_timestep).days * 24
    elif freq == 'a': # years
        duration =np.ceil((last_timestep - first_timestep).days / 365)
    elif freq == 'm': # months
        duration =np.ceil((last_timestep - first_timestep).days / 30)
    elif freq == 'w': # weeks
        duration =np.ceil((last_timestep - first_timestep).days / 7)
    elif freq == 't': # minutes
        duration =np.ceil((last_timestep - first_timestep).seconds / 60)
    elif freq == '5min': # minutes
        duration = np.ceil((last_timestep - first_timestep).seconds / 300)  # 5 minutes = 300 seconds
    else:
        print(f'Error: freq {freq} is not supported.')
        raise NotImplementedError
    
    # return if no missing timesteps
    if duration == df.shape[0]: return
    
    # verbose only for train data 
    if set_type == 0:
        print(f'Data from {first_timestep} to {last_timestep}.')
        
        print(f'{duration} timesteps are present from {df.shape[0]}.')

    # fill missing timesteps
    complete_index = pd.date_range(
        first_timestep, end=last_timestep, 
        # note that the freq is different from self.freq
        # TODO: generalize this
        freq='5min',  # '5T' indicates a 5-minute frequency
        name=time_col
    )
    #changed fillna methoh ffill to linear interpolation
    complete_index = pd.DataFrame({time_col: pd.date_range(start=df[time_col].min(), end=df[time_col].max(), freq='5min')})

    # Merge on the specified time column, filling in missing timestamps
    df = df.merge(complete_index, on=time_col, how='right').sort_values(by=time_col)
    
    return df

class Dataset_Custom(Dataset):
    def __init__(
        self, args, flag='train', 
        time_col='date'
    ):
        # size [seq_len, label_len, pred_len]
        self.args = args
    
        self.seq_len = args.seq_len
        self.label_len = args.label_len
        self.pred_len = args.pred_len

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        #forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate
        self.features = args.features
        self.target = args.target
        self.scale = not args.no_scale
        print(f'(self scale_{self.scale})')
        self.timeenc = 0 if args.embed != 'timeF' else 1
        self.freq = args.freq

        self.root_path = args.root_path
        self.data_path = args.data_path
        self.time_col = time_col
        self.scaler = {}
        self.percent = args.percent
        assert 0<=self.percent<=100, f'Error: percent {self.percent} is not within [0, 100].'
        
        self.__read_data__()

    def __read_data__(self):
        # Load data
        df_raw = pd.read_csv(
            os.path.join(self.root_path, self.data_path)
        )
        time_col = self.time_col
        df_raw[time_col] = pd.to_datetime(df_raw[time_col])
        
        # Fill missing timesteps
        '''df_raw = fill_missing_timesteps(
            df_raw, time_col, self.freq, self.set_type
        )'''
        df_raw = df_raw.fillna(method='ffill').fillna(method='bfill')
        #df_raw=df_raw.interpolate(method='linear')
        df_patient=df_raw
        patient_ids = df_raw['pid'].unique()
        num_patients = len(patient_ids)
        print(num_patients)
        num_train = int(num_patients * 0.8)
        num_test = int(num_patients * 0.1)
        num_vali = num_patients - num_train - num_test

        train_ids = patient_ids[:num_train]
        print(train_ids)
        vali_ids = patient_ids[num_train:num_train + num_vali]
        print(vali_ids)

        test_ids = patient_ids[num_train + num_vali:]
        if (self.data_path=='ohio.csv'):
            test_ids = patient_ids[:]
        if (self.data_path=='dclp3uniq.csv'):
            print('*******')
            print(num_train + num_vali)
            test_ids = patient_ids[num_train + num_vali:]
            print(test_ids)
        if self.set_type == 0:  # Train set
            df_raw = df_raw[df_raw['pid'].isin(train_ids)]
        elif self.set_type == 1:  # Validation set
            df_raw = df_raw[df_raw['pid'].isin(vali_ids)]
        elif self.set_type == 2:  # Test set
            df_raw = df_raw[df_raw['pid'].isin(test_ids)]
            print(test_ids)

        if self.set_type == 2:  # Test set
            # Set index to the start index of each test patient's data
            self.index = df_raw.groupby('pid').head(1).reset_index(drop=True)[['pid', time_col]]
        else:
            # Default indexing for training/validation
            self.index = df_stamp[[time_col]].iloc[
                self.seq_len - 1: -self.pred_len
            ].reset_index(drop=True)
        # Select relevant columns
        self.target = 'cgm'
        if self.features == 'MS':
            cols_data = ['bolus', 'meal']
            df_raw = df_raw[[time_col] + cols_data + [self.target]]
        elif self.features == 'S':
            df_raw = df_raw[[time_col] + [self.target]]
        else:
            cols_data = ['meal', 'bolus', 'cgm']
            self.target = cols_data
            df_raw = df_raw[[time_col] + cols_data]

        # Ensure unique patients in each set using 'pid'
       
        

        # Define borders
        num_total = len(df_raw)
        border1 = 0
        border2 = num_total

        # Handle percentage splits for training set
        if self.set_type == 0 and self.args.percent < 100:
            percent = self.args.percent
            length = num_total - self.seq_len - self.pred_len
            print(f'Taking {percent}% of {length}.')
            border1 = int(length * (100 - percent) / 100)

        # Select features and targets
        if self.features in ['M', 'MS']:
            cols_data = ['meal', 'bolus', 'cgm']
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        df_stamp = df_raw[[time_col]].iloc[border1:border2].reset_index(drop=True)
        df_stamp[time_col] = pd.to_datetime(df_stamp[time_col])

        # Generate time features
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp[time_col].apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp[time_col].apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp[time_col].apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp[time_col].apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop([time_col], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp[time_col].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        # Prepare final data
        if 'pid' not in df_patient.columns:
            raise KeyError("The 'pid' column is not found in the DataFrame.")
        self.patient_ids = df_patient['pid'].iloc[border1:border2].values  # Extract patient IDs

        self.data_x = self.data_y = df_data.iloc[border1:border2].values
        self.data_stamp = data_stamp
        
        print(self.index)


    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
       
        
        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        patient_id_x = self.patient_ids[s_begin:s_end]  # Assuming patient_ids are aligned with data_x
        patient_id_y= self.patient_ids[r_begin:r_end]  # Assuming patient_ids are aligned with data_x
        if self.scale:
            scaler = StandardScaler().fit(seq_x)

            seq_x = scaler.transform(seq_x) 
            seq_y = scaler.transform(seq_y)
            self.scaler[index] = scaler
        
        return seq_x, seq_y, seq_x_mark, seq_y_mark, patient_id_x,patient_id_y

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1
    def handle_shape_mismatch(self, data, scaler):
        # Get the number of features the scaler was trained on
        expected_features = scaler.mean_.shape[0]  # This is the number of features the scaler was trained with

        # Check if the number of features in the data matches the scaler's expectations
        if data.shape[1] != expected_features:
            print(f"Shape mismatch! Expected {expected_features} features but got {data.shape[1]} features.")
            
            # Option 1: You can reshape or truncate/pad the data to match the expected features
            if data.shape[1] < expected_features:
                print(f"Padding data to match expected number of features.")
                padding = np.zeros((data.shape[0], expected_features - data.shape[1]))
                data = np.hstack([data, padding])  # Padding with zeros (or use other strategies)

            elif data.shape[1] > expected_features:
                print(f"Truncating data to match expected number of features.")
                data = data[:, :expected_features]  # Truncate the data to match the expected number of features
           
        return data
    def inverse_transform(self, scaler, data):
        if not self.scale: return data
        if scaler is None:
            print('Error ! The scaler is None.')
            return data
        
        if len(data.shape)==1:
            print('pred here')
            data = scaler.inverse_transform(data.reshape(-1, 1))
            return data.flatten()
        elif len(data.shape)>2:
            print('pred here >2')

            prev_shape = data.shape
            data = data.reshape(-1, data.shape[-1])
            data = scaler.inverse_transform(data)
            return data.reshape(prev_shape)
        
           
        return scaler.inverse_transform(data)
    
class MultiTimeSeries(Dataset):
    def __init__(
        self, args, flag='train', time_col='date'
    ):
        # size [seq_len, label_len, pred_len]
        # info

        self.seq_len = args.seq_len
        self.label_len = args.label_len
        self.pred_len = args.pred_len
        self.flag = flag
        
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        
        self.features = args.features
        self.target = args.target
        self.scale = not args.no_scale
        self.split = (0.8, 0.1, 0.1)
        self.dry_run = args.dry_run
        
        self.args = args
        self.ranges = None
        
        self.group_id = args.group_id
        self.time_col = time_col
        self.time_steps = self.seq_len + self.pred_len
        self.scaler = {}
        self.__read_data__()
        
    def split_data(self, df_raw):
        time_col = self.time_col
        min_year = df_raw[time_col].min()
        
        self.min_year = min_year
        df_raw[time_col] -= min_year
        
        # split the data into train, val, test by time column
        pids = (df_raw['pid'].unique())
        train_split, val_split, test_split = self.split

        train_start = 0
        train_end = int(len(pids) * train_split)
        val_end = int(len(pids) * (train_split + val_split))
        test_end = len(pids)

        if self.set_type == 0:
            print('Minimum year ', min_year)
            print(f"Split years:\n \
                Train: {[y+min_year for y in pids[train_start: train_end]]}\n \
                Validation: {[y+min_year for y in pids[train_end: val_end]]}\n \
                Test: {[y+min_year for y in pids[val_end: test_end]]}\n")
        
        # Set borders
        border1s = [0, train_end - self.seq_len, val_end - self.seq_len]
        border2s = [train_end, val_end, test_end]
        
        border1 = pids[border1s[self.set_type]]
        border2 = pids[border2s[self.set_type]-1]
        
        if self.set_type == 0 and self.args.percent < 100:
            percent = self.args.percent
            length = border2 - self.seq_len - self.pred_len - border1
            if length < 100:
                print(f'Warning: Length {length} is less than 100. Chosing by groups.')
                groups = df_raw[self.group_id].unique()
                choice_size = len(groups) * percent//100
                chosen_groups = np.random.choice(groups, choice_size, replace=False)
                df_raw = df_raw[df_raw[self.group_id].isin(chosen_groups)]
                print(f'Selected {len(chosen_groups)} groups among {len(groups)}.')
            else:
                border1 = length * (100-percent)//100 + border1
                
        self.border1, self.border2 = border1, border2
        
        # filter out data
        df_data = df_raw[
            (df_raw[time_col]>=self.border1) & (df_raw[time_col]<=self.border2)
        ].copy().reset_index(drop=True)
        return df_data
        
    def __read_data__(self):
        # read and clean dataset
        df = pd.read_csv(os.path.join(self.args.root_path,self.args.data_path))
        time_steps = self.time_steps
        
        #df.sort_values(by=self.time_col, inplace=True)
        
        df = self.split_data(df)
        df, selected_columns = self.scale_data(df)
        ranges, data, data_stamp = [], [], []
        
        for identifier, df in tqdm(
            df.groupby(self.group_id), desc='Preparing data',
            disable=self.args.disable_progress
        ):
            num_entries = len(df)
            if num_entries < time_steps: continue
            
            for i in range(num_entries - time_steps + 1):
                sliced = df.iloc[i:i + time_steps]
                data.append(sliced[selected_columns])
    
                data_stamp.append(sliced[[self.time_col]].values)
                ranges.append((identifier, i))
            if self.dry_run: break

        self.data = np.array(data)
        self.data_stamp = np.array(data_stamp)      
        self.ranges = ranges
        
    @property    
    def index(self):
        indices = []
        for identifier, start_idx in self.ranges:
            indices.append(
                (identifier, start_idx + self.border1 + self.seq_len + self.min_year)
            )
            
        return pd.DataFrame(
            indices, columns=[self.group_id, self.time_col]
        )
            
    # TODO: add group scaling
    def scale_data(self, df_raw):
        group_id, time_col, target = self.group_id, self.time_col, self.target
        print('Scaling data.')
        # get input features
        input_cols = [
            col for col in df_raw.columns \
                if col not in [group_id, time_col, target]
        ]
        # not all input columns will not be selected for training
        #Important: targets need to be at the end
        if self.features == 'S': selected_columns = [target]
        else: selected_columns = input_cols + [target]
        
        # input feature categories by type
        categorical_features = [
            col for col in selected_columns if df_raw[col].dtype == 'object' or col.endswith('_ID')
        ]
        
        # selected_columns = [col for col in selected_columns if col not in categorical_features]
        self.selected_columns = selected_columns

        numerical_features = [
            col for col in selected_columns if col not in [time_col] + categorical_features + [target]
        ]
        
        # only print one for training data, no need for repetition
        if self.set_type == 0:
            print(f'Categoricals or ID: {categorical_features}.')
            print(f'Numericals: {numerical_features}.')
            print(f'Time column {time_col}, target {target}.')
        
        # not using categorical features for now
        # scaling must be done for categorical features
        if len(categorical_features) > 0:
            # Must scale categorical or object features
            cat_encoder = OrdinalEncoder(dtype=int)
            # fitted on whole dataset to handle unknown labels
            cat_encoder.fit(df_raw[categorical_features])
            df_raw.loc[:, categorical_features] = cat_encoder.transform(
                df_raw[categorical_features]
            )
            
        return df_raw, selected_columns
        
    def __getitem__(self, index):
        s_end = self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data[index][:s_end]
        seq_y = self.data[index][r_begin:r_end]
        
        seq_x_mark = self.data_stamp[index][:s_end]
        seq_y_mark = self.data_stamp[index][r_begin:r_end]
        
        if self.scale:
            if self.features == 'MS':
                scaler = StandardScaler().fit(seq_x[:, :-1])
                seq_x[:, :-1] = scaler.transform(seq_x[:, :-1])
                seq_y[:, :-1] = scaler.transform(seq_y[:, :-1])
                
                scaler = StandardScaler().fit(seq_x[:,-1:])
                seq_x[:, -1:] = scaler.transform(seq_x[:, -1:])
                seq_y[:, -1:] = scaler.transform(seq_y[:, -1:])
            else:
            # assuming inputs are all numerical features
                scaler = StandardScaler().fit(seq_x)

                seq_x = scaler.transform(seq_x) 
                seq_y = scaler.transform(seq_y)
            
            self.scaler[index] = scaler
        
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data) # - self.seq_len - self.pred_len + 1
    
    def inverse_transform(self, scaler, data):
        if not self.scale: return data
        if scaler is None:
            print('Error ! The scaler is None.')
            return data
        
        if len(data.shape)==1:
            data = scaler.inverse_transform(data.reshape(-1, 1))
            return data.flatten()
        elif len(data.shape)>2:
            prev_shape = data.shape
            data = data.reshape(-1, data.shape[-1])
            data = scaler.inverse_transform(data)
            return data.reshape(prev_shape)
        
        return scaler.inverse_transform(data)