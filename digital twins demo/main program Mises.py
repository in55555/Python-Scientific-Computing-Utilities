import socket
from threading import Thread
import json
import joblib

FuncS11 = joblib.load(r'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S11.pkl')
FuncS22 = joblib.load(r'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S22.pkl')
FuncS33 = joblib.load(r'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S33.pkl')
FuncS12 = joblib.load(r'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_S12.pkl')
FuncMises = joblib.load(r'D:/Doctoral study/Digital twins and machine learning/Working disk/digital twins demo/surrogate model/RBF_surrogate_model_Mises.pkl')

def rbf_surrogate_model_Mises(temperature):
    temperature = float(temperature)
    surrogate_model_Mises = []
    for j in range(533):
        surrogate_model_Mises.append(round((FuncMises[j](temperature).tolist()), 20))
    return surrogate_model_Mises

def toUnity(temperature, message):
    temperature = temperature.replace('temperature', '')
    temperature = float(temperature)
    Mises = rbf_surrogate_model_Mises(temperature)
    Mises = json.dumps(Mises)
    Mises = Mises.encode(encoding='UTF-8')
    message.send(Mises)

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
