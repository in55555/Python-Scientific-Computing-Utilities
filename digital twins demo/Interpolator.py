import pandas as pd
import time
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from scipy.interpolate import Rbf

model3D = pd.read_csv(r'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/3Dmodelmesh.csv', header=None, dtype='float64')
model3D.columns = ['X', 'Y', 'Z']

temperature1 = ['0', '10', '20', '30', '40', '50', '60', '70', '80', '90', '100', '110', '120', '130', '140', '150']
temperature2 = list(range(0,160,10))

for i1, j1 in zip(temperature1, temperature2):
    data = pd.read_csv(f'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/training data/Data{i1}_2fromAbaqus.csv', encoding='gbk', index_col='Node')

    data = data.drop_duplicates(subset=['X', 'Y', 'Z'])
    data.columns = ['S11', 'S22', 'S33', 'S12','Mises','X','Y','Z']
    knn = KNeighborsClassifier(n_neighbors=1, algorithm='ball_tree')
    y = [1] * len(data)
    knn.fit(data.loc[:, 'X':'Z'], y)
    distance, points = knn.kneighbors(model3D.iloc[:, 0:3], n_neighbors=15, return_distance=True)
    
    data_selected = np.zeros((15, 8))
    funcsS11 = []
    funcsS22 = []
    funcsS33 = []
    funcsS12 = []
    funcsMises = []
    
    start = time.perf_counter()

    for i in range(len(model3D)):
        for j in range(15):
            data_selected[j, :] = data.iloc[points[i, j], :]
        funcS11 = Rbf(data_selected[:, 5], data_selected[:, 6], data_selected[:, 7], data_selected[:, 0], kernel='gaussian')
        funcS22 = Rbf(data_selected[:, 5], data_selected[:, 6], data_selected[:, 7], data_selected[:, 1], kernel='gaussian')
        funcS33 = Rbf(data_selected[:, 5], data_selected[:, 6], data_selected[:, 7], data_selected[:, 2], kernel='gaussian')
        funcS12 = Rbf(data_selected[:, 5], data_selected[:, 6], data_selected[:, 7], data_selected[:, 3], kernel='gaussian')
        funcMises = Rbf(data_selected[:, 5], data_selected[:, 6], data_selected[:, 7], data_selected[:, 4], kernel='gaussian')
        funcsS11.append(funcS11)
        funcsS22.append(funcS22)
        funcsS33.append(funcS33)
        funcsS12.append(funcS12)
        funcsMises.append(funcMises)
    end = time.perf_counter()
    print('time： ', end - start, 's')
    tempS11 = []
    tempS22 = []
    tempS33 = []
    tempS12 = []
    tempMises = []
    for i in range(len(model3D)):
        tempS11.append(funcsS11[i](model3D.iloc[i, 0], model3D.iloc[i, 1], model3D.iloc[i, 2]))
    dataS11_max = max(tempS11)
    dataS11_min = min(tempS11)
    for i in range(len(model3D)):
        tempS22.append(funcsS22[i](model3D.iloc[i, 0], model3D.iloc[i, 1], model3D.iloc[i, 2]))
    dataS22_max = max(tempS22)
    dataS22_min = min(tempS22)
    for i in range(len(model3D)):
        tempS33.append(funcsS33[i](model3D.iloc[i, 0], model3D.iloc[i, 1], model3D.iloc[i, 2]))
    dataS33_max = max(tempS33)
    dataS33_min = min(tempS33)
    for i in range(len(model3D)):
        tempS12.append(funcsS12[i](model3D.iloc[i, 0], model3D.iloc[i, 1], model3D.iloc[i, 2]))
    dataS12_max = max(tempS12)
    dataS12_min = min(tempS12)
    for i in range(len(model3D)):
        tempMises.append(funcsMises[i](model3D.iloc[i, 0], model3D.iloc[i, 1], model3D.iloc[i, 2]))
    dataMises_max = max(tempMises)
    dataMises_min = min(tempMises)
    model3D['S11'] = tempS11
    model3D['S22'] = tempS22
    model3D['S33'] = tempS33
    model3D['S12'] = tempS12
    model3D['Mises'] = tempMises
    model3D.to_csv(f'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/3Dmodelmesh_data{j1}.csv', index=False)
