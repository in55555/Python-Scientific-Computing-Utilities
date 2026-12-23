using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using System;
using System.IO;
using System.Linq;
using System.Net.Sockets;
using System.Text;
using UnityEngine.UI;
using Unity.VisualScripting;
using System.Drawing;
using UnityEngine.UIElements;

public class Stress_visualization : MonoBehaviour
{
    ArrayList list_node = new ArrayList();
    ArrayList list_nodeNumber = new ArrayList();
    public GameObject laminate;
    public int nodes = 0;
    private float[] rbf_surrogate_model_S11;
    private string temp;
    public UnityEngine.UI.Slider sliderTemperature;
    public float S11_max;
    public float S11_min;
    // Start is called before the first frame update
    void Start()
    {
        list_node = ReadFile_node();
        list_nodeNumber = ReadFile_nodeNumber();
        CreateMesh();

    }

    // Update is called once per frame
    void Update()
    {
        S11_Contour();
    }

    ArrayList ReadFile_node()
    {
        string path = (Application.streamingAssetsPath + "/" + "3Dmodelmesh.csv");
        FileInfo fileInfo = new FileInfo(path);
        string row = "";
        StreamReader reader;
        ArrayList vectorList = new ArrayList();

        if (fileInfo.Exists)
        {
            reader = new StreamReader(path);
        }
        else
        {
            UnityEngine.Debug.Log("The file for nodes of mesh is not existed.");
            return null;
        }
        while ((row = reader.ReadLine()) != null)
        {
            string[] coordinates = row.Split(","[0]);
            Vector3 NodesCoordinates = new Vector3(float.Parse(coordinates[0]), float.Parse(coordinates[1]), float.Parse(coordinates[2]));
            vectorList.Add(NodesCoordinates);
        }
        return vectorList;
    }

    ArrayList ReadFile_nodeNumber()
    {
        string path = (Application.streamingAssetsPath + "/" + "node number.csv");
        FileInfo fileInfo = new FileInfo(path);
        string row = "";
        StreamReader reader;
        ArrayList vectorList = new ArrayList();

        if (fileInfo.Exists)
        {
            reader = new StreamReader(path);
        }
        else
        {
            UnityEngine.Debug.Log("The file for nodes of model-building is not existed.");
            return null;
        }
        while ((row = reader.ReadLine()) != null)
        {
            string[] Numbers = row.Split(","[0]);
            int nodeNumbers = int.Parse(Numbers[0]);
            vectorList.Add(nodeNumbers);
        }
        return vectorList;
    }
    void CreateMesh()
    {
        Mesh meshNeed = new Mesh();
        int number_node = list_node.Count;
        int number_nodenumber = list_nodeNumber.Count;
        nodes = number_node;
        rbf_surrogate_model_S11 = new float[number_node];

        Console.WriteLine(number_node);
        Console.WriteLine(number_nodenumber);

        Vector3[] points = new Vector3[number_node];
        int[] tringel = new int[number_nodenumber];
        for (int i = 0; i < number_node; ++i)
        {
            points[i] = (Vector3)list_node[i];
        }
        for (int j = 0; j < number_nodenumber; j++)
        {
            tringel[j] = (int)list_nodeNumber[j];
        }

        meshNeed.vertices = points;
        meshNeed.triangles = tringel;

        UnityEngine.Color[] color_initial = new UnityEngine.Color[number_node];
        for (int k = 0; k < number_node; k++)
        {
            color_initial[k] = UnityEngine.Color.white;

        }
        meshNeed.colors = color_initial;
        laminate.GetComponent<MeshFilter>().mesh = meshNeed;
    }

    void S11_Contour()
    {
        Socket ClientSocket = FindObjectOfType<socket>().ClientSocket;
        string message;
        UnityEngine.Color[] colors = new UnityEngine.Color[nodes];
        message = "temperature" + sliderTemperature.value;
        byte[] messageSend = Encoding.UTF8.GetBytes(message);
        ClientSocket.Send(messageSend);

        byte[] messageReceive = new byte[150000];
        ClientSocket.Receive(messageReceive);
        temp = Encoding.UTF8.GetString(messageReceive);
        messagecompiling();
//        S11_max = rbf_surrogate_model_S11.Max();
//        S11_min = rbf_surrogate_model_S11.Min();
        S11_max = 110900000;
        S11_min = 0;
        float scope = S11_max - S11_min;
        for (int k = 0; k < nodes; k++)
        {
            float temp_S11;
            temp_S11 = 2f / 3f * ((S11_max - rbf_surrogate_model_S11[k]) / scope);
            colors[k] = UnityEngine.Color.HSVToRGB(temp_S11, 1, 1);
        }
        laminate.GetComponent<MeshFilter>().mesh.colors = colors;
    }

    public void messagecompiling()
    {
        int j = 0;
        int i = 1;
        string tempchar = "";
        while (temp[i] != ']')
        {
            if (temp[i] != ',')
            {
                tempchar += temp[i];
                i++;
            }
            if (temp[i] == ',')
            {
                rbf_surrogate_model_S11[j] = (float)Convert.ToDouble(tempchar);
                tempchar = "";
                j++;
                i++;
                //print(rbf_[j - 1]);
            }

        }
    }
}
