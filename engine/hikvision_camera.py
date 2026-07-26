#!/usr/bin/env python3
"""Hikvision MV-CE050 camera wrapper for Qt integration."""
import os, sys, time, ctypes
import numpy as np
import cv2

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Setup DLL path — critical for MVS SDK to find MvCameraControl.dll
os.add_dll_directory(os.path.join(PROJECT, 'engine', 'MVS_DLL'))
os.environ['MVCAM_COMMON_RUNENV'] = 'D:/MVS/Development'
sys.path.insert(0, os.path.join(PROJECT, 'engine', 'MvImport'))

from MvCameraControl_class import *


class HikvisionCamera:
    """Minimal Hikvision USB camera wrapper. Works with MV-CE050-30UC."""

    def __init__(self):
        self.cam = None
        self.device_index = 0
        self._initialized = False

    def enum_devices(self):
        """Return list of (name, serial) tuples."""
        devices = []
        MvCamera.MV_CC_Initialize()
        deviceList = MV_CC_DEVICE_INFO_LIST()
        tlayerType = MV_GIGE_DEVICE | MV_USB_DEVICE
        ret = MvCamera.MV_CC_EnumDevices(tlayerType, deviceList)
        for i in range(deviceList.nDeviceNum):
            dev_info = cast(deviceList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
            if dev_info.nTLayerType == MV_USB_DEVICE:
                name = ''.join([chr(c) for c in dev_info.SpecialInfo.stUsb3VInfo.chModelName if c != 0])
                sn = ''.join([chr(c) for c in dev_info.SpecialInfo.stUsb3VInfo.chSerialNumber if c != 0])
                devices.append((name, sn))
        MvCamera.MV_CC_Finalize()
        return devices

    def open(self, device_index=0):
        """Open camera by index."""
        MvCamera.MV_CC_Initialize()
        deviceList = MV_CC_DEVICE_INFO_LIST()
        tlayerType = MV_GIGE_DEVICE | MV_USB_DEVICE
        MvCamera.MV_CC_EnumDevices(tlayerType, deviceList)

        if device_index >= deviceList.nDeviceNum:
            return False

        self.cam = MvCamera()
        stDeviceList = cast(deviceList.pDeviceInfo[device_index], POINTER(MV_CC_DEVICE_INFO)).contents
        ret = self.cam.MV_CC_CreateHandle(stDeviceList)
        if ret != 0:
            return False

        ret = self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            return False

        # Set trigger mode off (free run) + manual exposure
        self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        self.cam.MV_CC_SetFloatValue("ExposureTime", 30000.0)  # 30ms (原值，已验证可用)
        self.cam.MV_CC_SetFloatValue("Gain", 10.0)             # moderate gain

        ret = self.cam.MV_CC_StartGrabbing()
        self._initialized = (ret == 0)
        return self._initialized

    def grab_frame(self, timeout_ms=1000):
        """Grab one frame, return BGR numpy array or None."""
        if not self._initialized or self.cam is None:
            return None

        stOutFrame = MV_FRAME_OUT()
        memset(byref(stOutFrame), 0, sizeof(stOutFrame))

        ret = self.cam.MV_CC_GetImageBuffer(stOutFrame, timeout_ms)
        if ret != 0 or stOutFrame.pBufAddr is None:
            return None

        w = stOutFrame.stFrameInfo.nWidth
        h = stOutFrame.stFrameInfo.nHeight
        src_fmt = stOutFrame.stFrameInfo.enPixelType

        # Try BGR8 first (most reliable for color sensors)
        bufSize = w * h * 3
        dstBuffer = (c_ubyte * bufSize)()
        stConvertParam = MV_CC_PIXEL_CONVERT_PARAM_EX()
        memset(byref(stConvertParam), 0, sizeof(stConvertParam))
        stConvertParam.pSrcData = stOutFrame.pBufAddr
        stConvertParam.nSrcDataLen = stOutFrame.stFrameInfo.nFrameLen
        stConvertParam.enSrcPixelType = src_fmt
        stConvertParam.nWidth = w
        stConvertParam.nHeight = h
        stConvertParam.enDstPixelType = PixelType_Gvsp_BGR8_Packed
        stConvertParam.pDstBuffer = dstBuffer
        stConvertParam.nDstBufferSize = bufSize

        ret = self.cam.MV_CC_ConvertPixelTypeEx(stConvertParam)
        self.cam.MV_CC_FreeImageBuffer(stOutFrame)

        if ret == 0:
            img = np.frombuffer(dstBuffer, dtype=np.uint8, count=w*h*3).reshape(h, w, 3)
            return img

        return None

    def close(self):
        if self.cam and self._initialized:
            self.cam.MV_CC_StopGrabbing()
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
            self._initialized = False
        try:
            MvCamera.MV_CC_Finalize()
        except:
            pass

    def __del__(self):
        self.close()
