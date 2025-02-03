import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
import pandas as pd

import pandas as pd
import scipy.signal as signal
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

def lag_corr(x,y):
    """
    Perform Cross-Correlation on x and y
    x    : 1st signal
    y    : 2nd signal

    returns
    lags : lags of correlation
    corr : coefficients of correlation
    """
    corr = signal.correlate(x, y)
    lags = signal.correlation_lags(len(x), len(y))
    max_lag = lags[np.argmax(corr)]
    return max_lag, lags, corr


def lag_mse(x, y, prediction_length):
    """
    Compute the lag with the minimum Mean Squared Error (MSE) between two signals.

    Parameters:
    ----------
    x : array-like
        The reference signal.
    y : array-like
        The delayed version of x (predicted signal).
    prediction_length : int, optional
        Maximum lag to consider. Defaults to min(100, 5% of the signal length).
    plot : bool, optional
        If True, plots the alignment between x and lagged y.

    Returns:
    -------
    best_lag : int
        The lag value that results in the lowest MSE.
    mse_values : np.ndarray
        Array of MSE values for each lag.
    """
    print(prediction_length)
    # Set maximum lag based on prediction length or default
    L = prediction_length if prediction_length else min(100, int(0.05 * len(x)))

    mse = np.zeros(L)

    for i in range(L):
        # Compute MSE for lag i
        mse[i] = np.mean((x[:len(x)-i] - y[i:])**2)

        # Optional plotting for visual analysis
        if False:
            plt.figure()
            plt.plot(x[:len(x)-i], label="True Value")
            plt.plot(y[i:], label=f"Prediction (Lag={i})")
            plt.xlabel("Time")
            plt.ylabel("Signal Value")
            plt.legend()
            plt.title(f"Lag {i} - MSE: {mse[i]:.4f}")
            plt.savefig(f"data_shift_{i}.png")
            plt.close()
    return np.argmin(mse), mse


def calculate_time_lag(true, pred, sampling_interval,pred_len):
   
    if not isinstance(true, np.ndarray) or not isinstance(pred, np.ndarray):
        raise ValueError("Inputs must be numpy arrays")
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: true {true.shape} != pred {pred.shape}")
    if true.size == 0 or pred.size == 0:
        raise ValueError("Empty input arrays")

    # Initialize time lags list
    time_lags = []
    if true.ndim == 3:
            true = true.squeeze(-1)
            pred = pred.squeeze(-1)
    # Set horizons
    
    # Calculate lag for each horizon
    # Extract and normalize data
    x = true[:, -1]
    y = pred[:,-1]
    # w = int(100*7*24*60/5)
    # overlap = 0.1
    # step = int(w * (1 - overlap))
    # lags = np.zeros(len(x)//step)
    # progress_bar = tqdm(range(0, len(x)-w, step), desc="Processing", unit="step", dynamic_ncols=True)
    # for idx, i in enumerate(progress_bar):
    #     if 0:
    #         # plot data
        #         plt.figure()
        #         plt.plot(x[i:i+w], label="True Value")
        #         plt.plot(y[i:i+w], label="Prediction")
        #         plt.legend()    
        #         plt.savefig("data.png")
        #         plt.close()
        #     lag, errs = lag_mse(x[i:i+w], y[i:i+w])
        #     # lag, lags_bin, corr = lag_corr(x[i:i+w], y[i:i+w])
        #     if 0:
        #         print("Maximum correlation is at lag = ", lag)
        #         plt.figure()
        #         plt.stem(lags_bin[w-10:w+10], corr[w-10:w+10])
        #         plt.savefig("correlation.png")
        #         plt.close()
        #     lags[idx] = lag
        #     progress_bar.set_postfix(mean_lag=f"{np.mean(lags[:idx+1]):.2f}")

    lag, errs = lag_mse(x, y,pred_len )
    print("Maximum mse is at lag = ", lag)
    lag_corr2, lags_bin, corr = lag_corr(x, y)
    print("Maximum correlation is at lag = ", lag_corr2)
    time_lags.append(lag * sampling_interval)
    # Convert to time units and return
    mean_lag = np.mean(time_lags)  if time_lags else 0
    return mean_lag 
    # It is ok that lag is negative with the function lag_corr, it means that the prediction is behind the true value
    # I implemented the lag_mse function to find the lag with the minimum mse, it gives similar results but lag_corr is more accurate
    # the lag in minutes is the lag in samples * 5 minutes

def RSE(pred, true):
    true_mean = true.mean()
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true_mean) ** 2))


def CORR(pred, true):
    true_mean = true.mean(0)
    pred_mean = pred.mean(0)
    u = ((true - true_mean) * (pred - pred_mean)).sum(0)
    d = np.sqrt(((true - true_mean) ** 2 * (pred - pred_mean) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))

def MSLE(pred, true):
    return MSE(np.log1p(pred), np.log1p(true))

def RMSLE(pred, true):
    return np.sqrt(MSLE(pred, true))

def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))

def SMAPE(pred, true):
    return np.mean(200 * np.abs(pred - true) / (np.abs(pred) + np.abs(true) + 1e-8))

def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))

def MARD(pred, true):
    return np.mean(np.abs((pred - true) / true)) * 100


def calculate_metrics(true, pred,historylen,predlen):
    mae = MAE(pred, true)
    rmse = RMSE(pred, true)
    rmsle = RMSLE(np.where(pred<0, 0, pred) , true)
    smape = SMAPE(pred, true)
    mard = MARD(pred, true)
    print(predlen)
    sampling_interval =5 # Assume data collected every 1 minute
    time_lag = calculate_time_lag(true, pred,sampling_interval,predlen)


    return mae, rmse, rmsle, smape, time_lag, mard

def calculate_results(y_true: np.ndarray, y_pred:np.ndarray):
    mae, rmse, rmsle, smape  = calculate_metrics(y_true, y_pred)
    
    return {
        'rmse': rmse, 'mae': mae, 
        'rmsle': rmsle, 'smape': smape
    }

def save_predictions_to_csv(y_true, y_pred, output_path='predictions.csv'):
    """
    Save true and predicted values to CSV file.
    
    Args:
        y_true (np.ndarray): True values, shape (num_samples)
        y_pred (np.ndarray): Predicted values, shape (num_samples)
        output_path (str): Path to save CSV file
        
    Returns:
        str: Path to saved CSV file
    """    
    # Create DataFrame
    df = pd.DataFrame()
    for i in range(y_true.shape[0]):
        df[f'true_{i}'] = y_true[i]
        df[f'pred_{i}'] = y_pred[i]
    
    # Save to CSV
    df.to_csv(output_path, index=True)
    return output_path