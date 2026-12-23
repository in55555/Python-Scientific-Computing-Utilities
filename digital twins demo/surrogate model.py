import numpy as np
import pandas as pd
import joblib
from scipy.interpolate import Rbf

def rbf_training(a, b):
    lenght = len(b)
    funcSurrogate = []
    for i in range(lenght):
        funcSurrogate.append(Rbf(a, b[i, :], function='cubic'))
    return funcSurrogate

temperature = np.array(['0', '10', '20', '30', '40', '50', '60', '70', '80', '90', '100', '110', '120', '130', '140', '150'])
surrogateDataS11 = np.zeros((533,16))
surrogateDataS22 = np.zeros((533,16))
surrogateDataS33 = np.zeros((533,16))
surrogateDataS12 = np.zeros((533,16))
surrogateDataMises = np.zeros((533,16))
for i in range(16):
    surrogateDataS11[:, i] = pd.read_csv(f'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/3Dmodelmesh_data{i*10}.csv').iloc[:, 3].values
    surrogateDataS22[:, i] = pd.read_csv(f'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/3Dmodelmesh_data{i*10}.csv').iloc[:, 4].values
    surrogateDataS33[:, i] = pd.read_csv(f'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/3Dmodelmesh_data{i*10}.csv').iloc[:, 5].values
    surrogateDataS12[:, i] = pd.read_csv(f'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/3Dmodelmesh_data{i*10}.csv').iloc[:, 6].values
    surrogateDataMises[:, i] = pd.read_csv(f'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/3Dmodelmesh_data{i*10}.csv').iloc[:, 7].values

print(surrogateDataMises.min())
print(surrogateDataMises.max())

FuncS11 = rbf_training(temperature, surrogateDataS11)
FuncS22 = rbf_training(temperature, surrogateDataS22)
FuncS33 = rbf_training(temperature, surrogateDataS33)
FuncS12 = rbf_training(temperature, surrogateDataS12)
FuncMises = rbf_training(temperature, surrogateDataMises)
joblib.dump(FuncS11, 'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S11.pkl')
joblib.dump(FuncS22, 'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S22.pkl')
joblib.dump(FuncS33, 'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S33.pkl')
joblib.dump(FuncS12, 'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S12.pkl')
joblib.dump(FuncMises, 'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_Mises.pkl')
