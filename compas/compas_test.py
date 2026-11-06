import os
import random
import sys
import time
import numpy as np
import torch
import argparse
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import MinMaxScaler
from pickle import load
from utils import *
from compas_loader import *
from COMONet import *

from sklearn.metrics import (mean_absolute_error, accuracy_score,
                            mean_absolute_percentage_error,
                            mean_squared_error, r2_score,roc_auc_score)




def test():
        
    DATA_PATH_test = os.path.join(f'{"./"}{"test.csv"}')
    test_dataset = COMPASdataLoader(csv_path= DATA_PATH_test)
    print(f"Testing Data Size : {len(test_dataset)}")
    test_dataloader = DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=True, drop_last=False)

    model = torch.load("./model.pth")

    model.eval()
    # number of parameter
    param_amount = 0
    for p in model.named_parameters():
        #print(p[0], p[1].numel())
        param_amount += p[1].numel()
    print('total param amount:', param_amount)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = 'cpu'
    print(device)
    model.to(device)

    criterion = torch.nn.BCEWithLogitsLoss()

    # predict
    with torch.no_grad():
        for j, (inputs, targets) in enumerate(test_dataloader):
            x = inputs.to(device)
            y = targets.to(device)
            outputs = model(x)
            test_loss = criterion(outputs, targets.to(device))

            true_y = targets.detach().numpy()
            pred_y = outputs.detach().numpy()
            pred_y_zero_one = np.where(pred_y > 0, 1, 0)
    
            acc = accuracy_score(true_y,pred_y_zero_one)
            auc = roc_auc_score(true_y,pred_y_zero_one)
                

    print('Test Loss: {:.5f}, Test acc: {:.5f}, Test auc: {:.5f}'.format(test_loss.item(), acc, auc))


            
if __name__ == "__main__":
    test()

