using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using System;
using System.Net;
using System.Net.Sockets;

public class socket : MonoBehaviour
{
    public Socket ClientSocket;

    // Start is called before the first frame update
    void Start()
    {
        socket_python_csharpe();
    }

    // Update is called once per frame
    void Update()
    {
        
    }

    public void socket_python_csharpe()
    {
        String IP = "127.0.0.1";
        int port = 8000;

        IPAddress ip = IPAddress.Parse(IP);  //将IP地址字符串转换成IPAddress实例
        ClientSocket = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp);//使用指定的地址簇协议、套接字类型和通信协议
        IPEndPoint endPoint = new IPEndPoint(ip, port); // 用指定的ip和端口号初始化IPEndPoint实例
        ClientSocket.Connect(endPoint);  //与远程主机建立连接

    }
}
