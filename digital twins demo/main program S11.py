import socket
from threading import Thread
import json
import joblib

FuncS11 = joblib.load(r'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S11.pkl')
FuncS22 = joblib.load(r'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S22.pkl')
FuncS33 = joblib.load(r'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S33.pkl')
FuncS12 = joblib.load(r'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S12.pkl')
FuncMises = joblib.load(r'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_Mises.pkl')

def rbf_surrogate_model_S11(temperature):
    temperature = float(temperature)
    surrogate_model_S11 = []
    #surrogate_model_S22 = ['S22']
    #surrogate_model_S33 = ['S33']
    #surrogate_model_S12 = ['S12']
    #surrogate_model_Mises = ['Mises']
    for j in range(533):
        surrogate_model_S11.append(round((FuncS11[j](temperature).tolist()), 20))
    #for j in range(533):
        #surrogate_model_S22.append(round((FuncS22[j](temperature).tolist()), 20))
    #for j in range(533):
        #surrogate_model_S33.append(round((FuncS33[j](temperature).tolist()), 20))
    #for j in range(533):
        #surrogate_model_S12.append(round((FuncS12[j](temperature).tolist()), 20))
    #for j in range(533):
        #surrogate_model_Mises.append(round((FuncMises[j](temperature).tolist()), 20))
    return surrogate_model_S11

#def rbf_surrogate_model_S22(temperature):
#    temperature = float(temperature)
#    surrogate_model_S22 = [2]
#    for j in range(533):
#        surrogate_model_S22.append(round((FuncS22[j](temperature).tolist()), 20))
#    return surrogate_model_S22

#def rbf_surrogate_model_S33(temperature):
#    temperature = float(temperature)
#    surrogate_model_S33 = [3]
#    for j in range(533):
#        surrogate_model_S33.append(round((FuncS33[j](temperature).tolist()), 20))
#    return surrogate_model_S33

#def rbf_surrogate_model_S12(temperature):
#    temperature = float(temperature)
#    surrogate_model_S12 = [4]
#    for j in range(533):
#        surrogate_model_S12.append(round((FuncS12[j](temperature).tolist()), 20))
#    return surrogate_model_S12

#def rbf_surrogate_model_Mises(temperature):
#    temperature = float(temperature)
#    surrogate_model_Mises = [5]
#    for j in range(533):
#        surrogate_model_Mises.append(round((FuncMises[j](temperature).tolist()), 20))
#    return surrogate_model_Mises

def toUnity(temperature, message):
    temperature = temperature.replace('temperature', '')
    temperature = float(temperature)
    S11 = rbf_surrogate_model_S11(temperature)
    S11 = json.dumps(S11)
    S11 = S11.encode(encoding='UTF-8')
    message.send(S11)

def ServerSocket(server):
    message, adress = server.accept()
    print('连接地址：', adress)
    while True:
        message_unity = message.recv(1024).decode()
        print(message_unity)
        if 'temperature' in message_unity:
            toUnity(message_unity, message)

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
ip_adress = ('127.0.0.1', 8000)
server.bind(ip_adress)
server.listen(5)
thread = Thread(target=ServerSocket, args=(server,))
thread.start()
