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

public class Debug : MonoBehaviour
{
    public UnityEngine.UI.Slider sliderTemperature;
    // Start is called before the first frame update
    void Start()
    {
        
    }

    // Update is called once per frame
    void Update()
    {
        string message;
        message = "temperature" + sliderTemperature.value;

    }
}
