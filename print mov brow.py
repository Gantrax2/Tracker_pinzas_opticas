import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
import os
from typing import List

import scipy.cluster.hierarchy as cluster
from scipy.spatial.distance import pdist
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from moviepy.video.io.VideoFileClip import VideoFileClip

import seaborn as sb
from matplotlib.animation import FuncAnimation
import matplotlib.gridspec as gs
import pandas as pd
import scipy.stats as st

import uncertainties as u
#%%

def mkdir(path, *args, **kwargs):
    try:
        os.makedirs(path, *args, **kwargs)
    except FileExistsError:
        pass

def mean(a):
    return sum(a)/len(a)
def lineal(x, a, b):
    return a*x+b

def get_first_frame(video_file):
    capture = cv.VideoCapture(video_file)
    _, frame = capture.read()
    frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    return frame


def cv_draw_text(dst, target, s):
    x, y = target
    cv.putText(dst, s, (x+1, y+1), cv.FONT_HERSHEY_PLAIN, 1.0,
               (0, 0, 0), thickness=2, lineType=cv.LINE_AA)
    cv.putText(dst, s, (x, y), cv.FONT_HERSHEY_PLAIN,
               1.0, (255, 255, 255), lineType=cv.LINE_AA)


def query_video_properties(video_file):
    capture = cv.VideoCapture(video_file)
    result = {}
    result['n_frames'] = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
    result['fps'] = capture.get(cv.CAP_PROP_FPS)
    result['width'] = capture.get(cv.CAP_PROP_FRAME_WIDTH)
    result['height'] = capture.get(cv.CAP_PROP_FRAME_HEIGHT)
    return result


def track_points(video_file, quality_level=0.1, max_points=500, screen_region=None, tolerance=5):
    capture = cv.VideoCapture(video_file)
    n_frames = query_video_properties(video_file)['n_frames']
    print(n_frames)
    success, prev_frame = capture.read()
    if not success:
        print("Error al leer el primer frame del video")
        return None
    prev_frame_gray = cv.cvtColor(prev_frame, cv.COLOR_BGR2GRAY)
    prev_points = cv.goodFeaturesToTrack(
        prev_frame_gray, maxCorners=500, minDistance=7, blockSize=7, qualityLevel=quality_level)
    n_points = len(prev_points)
    line_colors = np.random.randint(0, 255, (n_points, 3))
    mask = np.zeros_like(prev_frame)
    lk_params = dict(winSize=(15, 15),
                     maxLevel=2,
                     criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))
    point_holder = [prev_points[:, 0]]
    result = []
    for i in range(n_frames):
        # Agarrar el proximo frame
        success, frame = capture.read()
        if not success:
            print(f"Error al leer el frame nro. {i} del video")
            break
        frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        points, _, _ = cv.calcOpticalFlowPyrLK(
            prev_frame_gray, frame_gray, prev_points, None, **lk_params)
        points_reverse, _, _ = cv.calcOpticalFlowPyrLK(
            frame_gray, prev_frame_gray, points, None, **lk_params)
        status = abs(points-points_reverse).reshape(-1, 2).max(-1) < tolerance
        tracked_points = points[status]
        prev_tracked_points = prev_points[status]
        line_colors = line_colors[status]
        for j, (current, prev) in enumerate(zip(tracked_points, prev_tracked_points)):
            a, b = current.ravel()
            c, d = prev.ravel()
            mask = cv.line(mask, (int(a), int(b)),
                           (int(c), int(d)), line_colors[j].tolist(), 2)
            frame = cv.circle(frame, (int(a), int(b)),
                              5, line_colors[j].tolist(), -1)
        image = cv.add(frame, mask)
        cv_draw_text(image, (20, 20),
                     f'tracked points: {len(tracked_points)}')
        cv.imshow("track_points", image)
        cv.waitKey(1)
        prev_frame_gray = frame_gray.copy()
        prev_points = tracked_points.reshape(-1, 1, 2)
        if not all(status):
            temp = np.array(point_holder)
            temp = np.swapaxes(temp, 0, 1)
            temp = temp[status == False]
            temp = np.swapaxes(temp, 1, 2)
            result += temp.tolist()
            point_holder = np.array(point_holder)[:, status].tolist()
        else:
            point_holder.append(points[:, 0])
    cv.destroyAllWindows()
    point_holder = np.array(point_holder)
    point_holder = np.swapaxes(point_holder, 0, 1)
    point_holder = np.swapaxes(point_holder, 1, 2)
    result += point_holder.tolist()
    return result

#ruta = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\40_60 laser 5.2 mW.avi"
ruta1 = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\mov_browneano_agua_45um\\01_muestra"
ruta2="_0.avi"
files=['0']#,'E','C']#,'B']
dens=['0%']#,'10%','30%']#,'40%']
listcant=[20,0,0]
r2Tarr={}
times={}
colors=['r','b','g','y','c','m']

converpxtom=0.000000094339622


for file in files:
    if file==1:
        pass
    else:
        if file=='2':
            toler=5
        elif file=='0':
            toler=10
        elif file=='B':
            toler=4
        else:
            toler=5
        ruta=ruta1+file+ruta2
        lista = track_points(ruta, quality_level=0.10, max_points=10, screen_region=None, tolerance=toler)
        color=colors[files.index(file)]
        puntos=[]
        for elem in range(len(lista)):
            if len(lista[elem][0])>=min([len(lista[listcant[files.index(file)]][0]),len(lista[listcant[files.index(file)]][1])]) and abs(mean(lista[elem][0])-lista[elem][0][0])>2:
                
                plt.figure(figsize=(10,6))
                plt.plot(np.array(lista[elem][0])*converpxtom*1e6,np.array(lista[elem][1])*converpxtom*1e6,'-o%s'%color,ms=2)
                plt.xlabel('X ($\mu$m)')
                plt.ylabel('Y ($\mu$m)')
                plt.grid()
                plt.savefig('mov_brouwneano_ejemplo_%i.png'%elem)
                plt.show()

