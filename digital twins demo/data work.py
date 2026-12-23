import pandas as pd

model3D = pd.read_csv(r'D:\Doctoral study/Digital twins and machine learning/Working disk/laminate_3Dmodel.csv', header=None, dtype='float32')
model3D.columns = ['X', 'Y', 'Z']

mesh = model3D.drop_duplicates()
mesh.to_csv(r'D:\Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/3Dmodelmesh.csv', index=False,header=None)

temp = list(range(0, len(mesh)))
mesh['number'] = temp

summodel = pd.merge(model3D, mesh, how='left')

number = summodel.number

number.to_csv(r'D:\Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/node number.csv', index=False,header=None)
