import os
import math
import pandas as pd
from math import sqrt
from numpy import concatenate
import matplotlib.pyplot as plt
import numpy as np
import time
import random
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pandas import DataFrame, concat
from scipy.io import savemat, loadmat
from sklearn.model_selection import KFold
from scipy.special import gamma
from matplotlib.pylab import mpl

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
mpl.rcParams['font.sans-serif'] = ['SimHei']
mpl.rcParams['axes.unicode_minus'] = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

class AttentionLayer(nn.Module):
    def __init__(self, time_steps, features):
        super(AttentionLayer, self).__init__()
        self.fc = nn.Linear(time_steps, time_steps)
        self.time_steps = time_steps
        self.features = features

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        a = x.permute(0, 2, 1)
        a = self.fc(a)
        a = torch.softmax(a, dim=-1)
        a = a.permute(0, 2, 1)
        out = x * a
        return out

def series_to_supervised(data, n_in=20, n_out=1, dropnan=True):
    n_vars = 1 if type(data) is list else data.shape[1]
    df = pd.DataFrame(data)
    cols, names = list(), list()
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [('var%d(t-%d)' % (j+1, i)) for j in range(n_vars)]
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [('var%d(t)' % (j+1)) for j in range(n_vars)]
        else:
            names += [('var%d(t+%d)' % (j+1, i)) for j in range(n_vars)]
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    if dropnan:
        agg.dropna(inplace=True)
    return agg

dataset = pd.read_csv(r"data/Cdata.csv")
dataset = dataset.iloc[:,1:]
dataset = dataset.dropna()
dataset = dataset.T
u = dataset.values

dataset1 = pd.read_csv(r"./data/WindPower1.csv", encoding='gbk')
data = dataset1.values[:,1]

prediction_test = []
actual_test = []

class BiLSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1, dropout=0.0, bidirectional=True):
        super(BiLSTMRegressor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout,
                            bidirectional=bidirectional)
        factor = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_size * factor, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

def initialization(pop, dim, ub, lb):
    return lb + np.random.rand(pop, dim) * (ub - lb)

def levy(d):
    beta = 1.5
    sigma = (gamma(1 + beta) * np.sin(np.pi * beta / 2) / (gamma((1 + beta) / 2) * beta * 2**((beta - 1) / 2)))**(1 / beta)
    u = np.random.randn(1, d) * sigma
    v = np.random.randn(1, d)
    step = u / np.abs(v)**(1 / beta)
    return step.flatten()

def tansig(x):
    return 2 / (1 + np.exp(-2 * x)) - 1

def fun(pop, P, T, Pt, Tt, train_X, train_y, test_X, test_y):
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)

    alpha = float(pop[0])
    hidden_nodes0 = int(pop[1])

    input_size = train_X.shape[2]
    time_steps = train_X.shape[1]
    output_size = train_y.shape[1]

    model = BiLSTMRegressor(input_size=input_size, hidden_size=hidden_nodes0, output_size=output_size).to(device)

    criterion = nn.SmoothL1Loss()
    optimizer = optim.Adam(model.parameters(), lr=alpha)

    epochs = 20
    batch_size = 32
    model.train()

    X_train_t = torch.tensor(train_X, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(train_y, dtype=torch.float32).to(device)
    X_val_t = torch.tensor(test_X, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(test_y, dtype=torch.float32).to(device)

    train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    def adjust_lr(epoch):
        if epoch % 10 == 0 and epoch != 0:
            for g in optimizer.param_groups:
                g['lr'] = g['lr'] * 0.5

    for epoch in range(epochs):
        model.train()
        adjust_lr(epoch)
        running_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

    model.eval()
    with torch.no_grad():
        preds = model(X_val_t).cpu().numpy()
        truth = y_val_t.cpu().numpy()
        F2 = np.mean(np.square((preds - truth)))
    return F2

def PLO(P, T, Pt, Tt, train_X, train_y, test_X, test_y):
    start_time = time.time()
    pop = 2
    max_iteration = 3
    FEs = 0
    it = 1
    fitness = np.inf * np.ones(pop)
    fitness_new = np.inf * np.ones(pop)
    dim = 2

    lb = np.array([0.001, 10])
    ub = np.array([0.01, 100])

    X = initialization(pop, dim, ub, lb)
    V = np.ones((pop, dim))
    X_new = np.zeros((pop, dim))

    for i in range(pop):
        fitness[i] = fun(X[i, :], P, T, Pt, Tt, train_X, train_y, test_X, test_y)
        FEs += 1

    SortOrder = np.argsort(fitness)
    X = X[SortOrder, :]
    fitness = fitness[SortOrder]
    Best_pos = X[0, :].copy()
    Best_score = fitness[0]

    curve = [Best_score]

    while FEs <= max_iteration:
        X_sum = np.sum(X, axis=0)
        X_mean = X_sum / pop
        w1 = tansig((FEs / max_iteration) ** 4)
        w2 = np.exp(-(2 * FEs / max_iteration) ** 3)

        for i in range(pop):
            a = np.random.rand() / 2 + 1
            V[i, :] = np.exp((1 - a) / 100 * FEs)
            LS = V[i, :]
            random_vector = lb + np.random.rand(1, dim) * (ub - lb)
            GS = levy(dim) * (X_mean - X[i, :] + random_vector.flatten() / 2)
            X_new[i, :] = X[i, :] + (w1 * LS + w2 * GS) * np.random.rand(1, dim)

        E = np.sqrt(FEs / max_iteration)
        A = np.random.permutation(pop)
        for i in range(pop):
            for j in range(dim):
                if (np.random.rand() < 0.05) and (np.random.rand() < E):
                    X_new[i, j] = X[i, j] + np.sin(np.random.rand() * np.pi) * (X[i, j] - X[A[i], j])

            Flag4ub = X_new[i, :] > ub
            Flag4lb = X_new[i, :] < lb
            X_new[i, :] = np.where(Flag4ub, ub, X_new[i, :])
            X_new[i, :] = np.where(Flag4lb, lb, X_new[i, :])

            fitness_new[i] = fun(X_new[i, :], P, T, Pt, Tt, train_X, train_y, test_X, test_y)
            FEs += 1
            if fitness_new[i] < fitness[i]:
                X[i, :] = X_new[i, :].copy()
                fitness[i] = fitness_new[i]

        SortOrder = np.argsort(fitness)
        X = X[SortOrder, :]
        fitness = fitness[SortOrder]
        if fitness[0] < Best_score:
            Best_pos = X[0, :].copy()
            Best_score = fitness[0]

        it += 1
        curve.append(Best_score)

    end_time = time.time()
    print(f"Optimization finished in {end_time - start_time:.2f} seconds")
    return Best_score, Best_pos, curve

for imf in u:
    imf = imf.reshape(-1, 1)
    imf = pd.DataFrame(imf)
    data_1 = pd.DataFrame(data)
    data_ = pd.concat((imf, data_1), axis=1)
    data_ = data_.values.astype('float32')

    n_in = 24
    n_out = 6
    n_vars = data_.shape[1]
    reframed = series_to_supervised(data_, n_in, n_out)

    contain_vars = []
    for i in range(1, n_in + 1):
        contain_vars += [('var%d(t-%d)' % (j, i)) for j in range(1, n_vars + 1)]

    data3 = reframed[contain_vars + ['var1(t)'] + [('var1(t+%d)' % (j)) for j in range(1, n_out)]]
    values = data3.values
    n_train_hours = int(values.shape[0] * 0.8)
    train = values[:n_train_hours, :]
    test = values[n_train_hours:, :]

    scaler = StandardScaler()
    train = scaler.fit_transform(train)
    test = scaler.transform(test)

    train_X, train_y = train[:, :n_in * n_vars], train[:, n_in * n_vars:]
    test_X, test_y = test[:, :n_in * n_vars], test[:, n_in * n_vars:]

    train_X = train_X.reshape((train_X.shape[0], n_in, n_vars))
    test_X = test_X.reshape((test_X.shape[0], n_in, n_vars))

    try:
        best_score, best_pos, curve = PLO(None, None, None, None, train_X, train_y, test_X, test_y)
        pop = best_pos
    except Exception as e:
        print("PLO 异常", e)
        pop = np.array([0.001, 32])

    alpha = float(pop[0])
    hidden_nodes0 = int(pop[1])

    input_size = train_X.shape[2]
    output_size = train_y.shape[1]
    model = BiLSTMRegressor(input_size=input_size, hidden_size=hidden_nodes0, output_size=output_size).to(device)
    criterion = nn.SmoothL1Loss()
    optimizer = optim.Adam(model.parameters(), lr=alpha)

    def adjust_lr_torch(optimizer, epoch):
        if epoch % 10 == 0 and epoch != 0:
            for g in optimizer.param_groups:
                g['lr'] = g['lr'] * 0.5

    X_train_t = torch.tensor(train_X, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(train_y, dtype=torch.float32).to(device)
    X_val_t = torch.tensor(test_X, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(test_y, dtype=torch.float32).to(device)

    train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=17, shuffle=False)

    epochs = 1
    model.train()
    for epoch in range(epochs):
        adjust_lr_torch(optimizer, epoch)
        total_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)

    model.eval()
    with torch.no_grad():
        yhat = model(X_val_t).cpu().numpy()

    yhat_flat = yhat.reshape(-1, 1)
    yhat_repeat = np.repeat(yhat_flat, n_in * n_vars + n_out, axis=-1)
    inv_yhat = scaler.inverse_transform(np.reshape(yhat_repeat, (len(yhat_repeat), n_in * n_vars + n_out)))[:, 0]
    inv_yhat = inv_yhat.reshape(-1, n_out)
    prediction_test.append(inv_yhat)

    test_y_flat = test_y.reshape(-1, 1)
    y_repeat = np.repeat(test_y_flat, n_in * n_vars + n_out, axis=-1)
    inv_y = scaler.inverse_transform(np.reshape(y_repeat, (len(test_y_flat), n_in * n_vars + n_out)))[:, 0]
    inv_y = inv_y.reshape(-1, n_out)
    actual_test.append(inv_y)

    plt.figure(figsize=(6,4), dpi=200)
    plt.xlabel('', fontsize=10)
    plt.ylabel('', fontsize=10)
    if 'curve' in locals():
        plt.plot(curve, 'r', linestyle="--", linewidth=0.5)
    plt.show()

mean_pre_test = []
if len(prediction_test) > 0:
    for i in range(0, len(prediction_test[0])):
        s = 0
        for j in range(0, len(prediction_test)):
            s = s + prediction_test[j][i]
        mean_pre_test.append(s)

mean_actual_test = []
if len(actual_test) > 0:
    for i in range(0, len(actual_test[0])):
        s = 0
        for j in range(0, len(actual_test)):
            s = s + actual_test[j][i]
        mean_actual_test.append(s)

def mape(y_true, y_pred):
    record = []
    for index in range(len(y_true)):
        if abs(y_true[index]) > 10:
            temp_mape = abs((y_pred[index] - y_true[index]) / y_true[index])
            record.append(temp_mape)
    return np.mean(record) * 100 if len(record) > 0 else np.nan

def evaluate_forecasts(test, forecasts, n_out):
    rmse_dic = {}
    mae_dic = {}
    mape_dic = {}
    r2_dic = {}
    for i in range(n_out):
        df = pd.DataFrame({})
        actual = [float(row[i]) for row in test]
        predicted = [float(forecast[i]) for forecast in forecasts]
        df['actual{}'.format(i)] = np.abs(actual)
        df['{}'.format(i)] = np.abs(predicted)
        df.to_csv(r'./forecasting/plo_bilstm_att{}.csv'.format(i))
        rmse = sqrt(mean_squared_error(actual, predicted))
        rmse_dic['t+' + str(i + 1) + ' RMSE'] = rmse
        mae = mean_absolute_error(actual, predicted)
        mae_dic['t+' + str(i + 1) + ' MAE'] = mae
        mape_ = mape(actual, predicted)
        mape_dic['t+' + str(i + 1) + ' MAPE'] = mape_
        r2 = r2_score(actual, predicted)
        r2_dic['t+' + str(i + 1) + ' R2'] = r2
    return rmse_dic, mae_dic, mape_dic, r2_dic
