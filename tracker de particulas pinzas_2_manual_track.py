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
TRESHOLDDIST=250

def find_min_ancho(x,y,ancho0,deltancho, ind0=0,ymin='', ymax='', expectedpeaks=0):
    report=True
    if ymin=='':
        ymin=-9e30
    if ymax=='':
        ymax=9e30
    if expectedpeaks==0:
        ancho=ancho0
        minimos=[]
        xmin=[]
        ymin=[]
        for i in range(ind0,len(x)):
            if i >ancho and i<len(x)-ancho-1:
                if y[i]>=ymin and y[i]<=ymax:
                    NOES=False
                    for n in range(ancho*2):
                        if i-(ancho+1)+n==i:
                            pass
                        else:
                            if y[i]>y[i-(ancho+1)+n]:
                                NOES=True
                                break
                    if NOES==False:
                        minimos.append(i)
                        xmin.append(x[i])
                        ymin.append(y[i])
    else:
        for G in range(deltancho):
            ancho=ancho0+G
            minimos=[]
            xmin=[]
            ymin=[]
            for i in range(ind0,len(x)):
                if i >ancho and i<len(x)-ancho-1:
                    if y[i]>=ymin and y[i]<=ymax:
                        NOES=False
                        for n in range(ancho*2):
                            if i-(ancho+1)+n==i:
                                pass
                            else:
                                if y[i]>y[i-(ancho+1)+n]:
                                    NOES=True
                                    break
                        if NOES==False:
                            minimos.append(i)
                            xmin.append(x[i])
                            ymin.append(y[i])

            if len(minimos)==expectedpeaks:
                #print('ancho',ancho)
                break
            elif G==deltancho-1:
                print('cannot found exactly the expectedpeaks number, result breaked with %i mins founded')
                report=False
    return minimos,xmin, ymin, report

def find_max_ancho(x,y,ancho0,deltancho, ind0=0,ymin='', ymax='', expectedpeaks=0):
    report=True
    if ymin=='':
        ymin=-9e30
    if ymax=='':
        ymax=9e30
    if expectedpeaks==0:
        ancho=ancho0
        xmax=[]
        ymax=[]
        maximos=[]
        for i in range(ind0,len(x)):
            if i >ancho and i<len(x)-ancho-1:
                if y[i]>=ymin and y[i]<=ymax:
                    NOES=False
                    for n in range(ancho*2):
                        if i-(ancho+1)+n==i:
                            pass
                        else:
                            if y[i]<y[i-(ancho+1)+n]:
                                NOES=True
                                break
                    if NOES==False:
                        xmax.append(x[i])
                        ymax.append(y[i])
                        maximos.append(i)
    else:
        for G in range(deltancho):
            ancho=ancho0+G
            maximos=[]
            xmax=[]
            ymax=[]
            for i in range(ind0,len(x)):
                if i >ancho and i<len(x)-ancho-1:
                    if y[i]>=ymin and y[i]<=ymax:
                        NOES=False
                        for n in range(ancho*2):
                            if i-(ancho+1)+n==i:
                                pass
                            else:
                                if y[i]<y[i-(ancho+1)+n]:
                                    NOES=True
                                    break
                        if NOES==False:
                            maximos.append(i)
                            xmax.append(x[i])
                            ymax.append(y[i])

            if len(maximos)==expectedpeaks:
                #print('ancho',ancho)
                break
            elif G==deltancho-1:
                print('cannot found exactly the expectedpeaks number, result breaked with %i maxs founded')
                report=False
    return maximos,xmax, ymax, report

def mse(img1, img2):
   h, w = img1.shape
   diff = cv.subtract(img1, img2)
   err = np.sum(diff**2)
   mse = err/(float(h*w))
   return mse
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

def norm(V):
    suma=0
    for vi in V:
        suma+=vi**2
    return (suma)**(1/2)
def M(x,y):
    return np.float32([
        [1, 0, x],
        [0, 1, y]
    ])
def fit_compose2_sum(frame, xyL, Rdist,fragL, iterate, new, forward):

    dist1=999
    XAsel=0
    YAsel=0
    XBsel=0
    YBsel=0
    if new:
        XA=xyL[0][0]
        YA=xyL[0][1]
        XB=xyL[1][0]
        YB=xyL[1][1]

        frameA = cv.warpAffine(fragL[0], M(XA,YA), (fragL[0].shape[1], fragL[0].shape[0]))
        frameB = cv.warpAffine(fragL[1], M(XB,YB), (fragL[1].shape[1], fragL[1].shape[0]))
        frameC=cv.add(frameA,frameB)
        '''
        for i in range(len(frame)):
            for n in range(len(frame[0])):
                try:
                    if any(fragL[1][i-YB][n-XB]):
                        frameC[i][n]=fragL[1][i-YB][n-XB]
                    else:
                        picha=picha2 #fuerzo error, picha2 no existe
                except:
                    try:
                        if any(fragL[0][i-YA][n-XA]):
                            frameC[i][n]=fragL[0][i-YA][n-XA]
                        else:
                            picha=picha2 #fuerzo error, picha2 no existe
                    except:
                        frameC[i][n]=np.array([0,0,0])
        '''
        dist2=0
        cant2=1
        for i in range(len(frame)):
            for n in range(len(frame[0])):
                if any(frameC[i][n]):
                    dist2+=norm(frameC[i][n]-frame[i][n])
                    cant2+=1
        dist2=dist2/cant2
        negrofile=[frame.copy()[0]]
        for col in range(len(frame[0])):
            negrofile[0][col]=np.array([0,0,0])
        cv.imshow('track_points',np.array(list(frameC)+negrofile+list(frame)))
        cv.waitKey(1)
        print('XA=',XA,'YA=',YA,'XB=',XB,'YB=',YB, 'Dist=',dist2, 'Dist_ant=', dist1)

        dist1=dist2
        XAsel=XA
        YAsel=YA
        XBsel=XB
        YBsel=YB

        return dist1,XAsel,YAsel,XBsel,YBsel, frameC, 0
    else:
        frameS=frameC
        founded=False
        h0=0
        dist_ant=999
        dist_ant2=999
        distL=[]
        if forward==1:
            for ang in [0]:#np.linspace(0,2*np.pi*99/100, 2*iterate):
                if founded:
                    break
                for r in np.linspace(0,Rdist, iterate):
                    if founded:
                        break
                    for ang2 in [0]:#np.linspace(0,(np.pi/4)*(iterate-1)/iterate, iterate):
                        if founded:
                            break
                        for r2 in np.linspace(0,Rdist, iterate):
                            h0+=1
                            cv_draw_text(frame, (10,10),str(h0)+'/'+str(2*iterate**2))
                            XA=xyL[0][0]+int(r*np.cos(ang))
                            YA=xyL[0][1]+int(r*np.sin(ang))
                            XB=xyL[1][0]+int(r2*np.cos(ang2))
                            YB=xyL[1][1]+int(r2*np.sin(ang2))

                            for i in range(len(frame)):
                                for n in range(len(frame[0])):
                                    try:
                                        if any(fragL[1][i-YB][n-XB]):
                                            frameC[i][n]=fragL[1][i-YB][n-XB]
                                        else:
                                            picha=picha2 #fuerzo error, picha2 no existe
                                    except:
                                        try:
                                            if any(fragL[0][i-YA][n-XA]):
                                                frameC[i][n]=fragL[0][i-YA][n-XA]
                                            else:
                                                picha=picha2 #fuerzo error, picha2 no existe
                                        except:
                                            frameC[i][n]=np.array([0,0,0])

                            dist2=0
                            cant2=1
                            for i in range(len(frame)):
                                for n in range(len(frame[0])):
                                    if any(frameC[i][n]):
                                        dist2+=norm(frameC[i][n]-frame[i][n])
                                        cant2+=1

                            dist2=dist2/cant2
                            distL.append(dist2)
                            negrofile=[frame.copy()[0]]
                            for col in range(len(frame[0])):
                                negrofile[0][col]=np.array([0,0,0])
                            cv.imshow('track_points',np.array(list(frameC)+negrofile+list(frame)))
                            cv.waitKey(1)
                            print('XA=',XA,'YA=',YA,'XB=',XB,'YB=',YB, 'Dist=',dist2, 'Dist_ant=', dist1, h0, '/',2*(iterate**2))


                            if h0>0:
                                if dist2<TRESHOLDDIST:
                                    frameS=frameC
                                    dist1=dist2
                                    XAsel=XA
                                    YAsel=YA
                                    XBsel=XB
                                    YBsel=YB
                                    founded=True
                                    print('breaked 0 dist founded')
                                    break
                                if dist2>dist_ant and dist_ant2>dist_ant:
                                    frameS=frameAnt
                                    XAsel=XAant
                                    YAsel=YAant
                                    XBsel=XBant
                                    YBsel=YBant
                                    dist1=dist_ant
                                    founded=True
                                    print('breaked minimo founded')
                                    break
                                elif dist2<dist1:
                                    frameS=frameC
                                    dist1=dist2
                                    XAsel=XA
                                    YAsel=YA
                                    XBsel=XB
                                    YBsel=YB
                            dist_ant=dist2
                            dist_ant2=dist_ant
                            frameAnt=frameC
                            XAant=XA
                            YAant=YA
                            XBant=XB
                            YBant=YB
        elif forward==-1: 
            for ang in [0]:#np.linspace(0,2*np.pi*99/100, 2*iterate):
                if founded:
                    break
                for r in np.linspace(0,Rdist, iterate):
                    if founded:
                        break
                    for ang2 in [0]:
                        if founded:
                            break
                        ang2=ang2+np.pi
                        for r2 in np.linspace(0,Rdist, iterate):
                            h0+=1
                            cv_draw_text(frame, (10,10),str(h0)+'/'+str(2*iterate**2))
                            XA=xyL[0][0]+int(r*np.cos(ang))
                            YA=xyL[0][1]+int(r*np.sin(ang))
                            XB=xyL[1][0]+int(r2*np.cos(ang2))
                            YB=xyL[1][1]+int(r2*np.sin(ang2))
                            for i in range(len(frame)):
                                for n in range(len(frame[0])):
                                    try:
                                        if any(fragL[1][i-YB][n-XB]):
                                            frameC[i][n]=fragL[1][i-YB][n-XB]
                                        else:
                                            picha=picha2 #fuerzo error, picha2 no existe
                                    except:
                                        try:
                                            if any(fragL[0][i-YA][n-XA]):
                                                frameC[i][n]=fragL[0][i-YA][n-XA]
                                            else:
                                                picha=picha2 #fuerzo error, picha2 no existe
                                        except:
                                            frameC[i][n]=np.array([0,0,0])

                            dist2=0
                            cant2=1
                            for i in range(len(frame)):
                                for n in range(len(frame[0])):
                                    if any(frameC[i][n]):
                                        dist2+=norm(frameC[i][n]-frame[i][n])
                                        cant2+=1

                            dist2=dist2/cant2
                            distL.append(dist2)
                            negrofile=[frame.copy()[0]]
                            for col in range(len(frame[0])):
                                negrofile[0][col]=np.array([0,0,0])
                            cv.imshow('track_points',np.array(list(frameC)+negrofile+list(frame)))
                            cv.waitKey(1)
                            print('XA=',XA,'YA=',YA,'XB=',XB,'YB=',YB, 'Dist=',dist2, 'Dist_ant=', dist1, h0, '/',2*(iterate**2))


                            if dist2<TRESHOLDDIST:
                                frameS=frameC
                                dist1=dist2
                                XAsel=XA
                                YAsel=YA
                                XBsel=XB
                                YBsel=YB
                                founded=True
                                print('breaked 0 dist founded')
                                break
                            elif dist2>dist_ant and dist_ant2>dist_ant:
                                frameS=frameAnt
                                XAsel=XAant
                                YAsel=YAant
                                XBsel=XBant
                                YBsel=YBant
                                dist1=dist_ant
                                founded=True
                                print('breaked minimo founded')
                                break
                            if dist2<dist1:
                                frameS=frameC
                                dist1=dist2
                                XAsel=XA
                                YAsel=YA
                                XBsel=XB
                                YBsel=YB

                            dist_ant=dist2
                            dist_ant2=dist_ant
                            frameAnt=frameC
                            XAant=XA
                            YAant=YA
                            XBant=XB
                            YBant=YB
                    
        else:
            for ang in [0]:#np.linspace(0,2*np.pi*99/100, 2*iterate):
                if founded:
                    break
                for r in np.linspace(0,Rdist, iterate):
                    if founded:
                        break

                    for ang in [0]:#np.linspace(0,2*np.pi*99/100, 2*iterate):
                        if founded:
                            break
                        for r in np.linspace(0,Rdist, iterate):
                            if founded:
                                break
                            for ang2 in [0]:#np.linspace(0,(np.pi/4)*(iterate-1)/iterate, iterate):
                                if founded:
                                    break
                                for r2 in np.linspace(0,Rdist, iterate):
                                    h0+=1
                                    cv_draw_text(frame, (10,10),str(h0)+'/'+str(2*iterate**2))
                                    XA=xyL[0][0]+int(r*np.cos(ang))
                                    YA=xyL[0][1]+int(r*np.sin(ang))
                                    XB=xyL[1][0]+int(r2*np.cos(ang2))
                                    YB=xyL[1][1]+int(r2*np.sin(ang2))

                                    for i in range(len(frame)):
                                        for n in range(len(frame[0])):
                                            try:
                                                if any(fragL[1][i-YB][n-XB]):
                                                    frameC[i][n]=fragL[1][i-YB][n-XB]
                                                else:
                                                    picha=picha2 #fuerzo error, picha2 no existe
                                            except:
                                                try:
                                                    if any(fragL[0][i-YA][n-XA]):
                                                        frameC[i][n]=fragL[0][i-YA][n-XA]
                                                    else:
                                                        picha=picha2 #fuerzo error, picha2 no existe
                                                except:
                                                    frameC[i][n]=np.array([0,0,0])

                                    dist2=0
                                    cant2=1
                                    for i in range(len(frame)):
                                        for n in range(len(frame[0])):
                                            if any(frameC[i][n]):
                                                dist2+=norm(frameC[i][n]-frame[i][n])
                                                cant2+=1

                                    dist2=dist2/cant2
                                    distL.append(dist2)
                                    negrofile=[frame.copy()[0]]
                                    for col in range(len(frame[0])):
                                        negrofile[0][col]=np.array([0,0,0])
                                    cv.imshow('track_points',np.array(list(frameC)+negrofile+list(frame)))
                                    cv.waitKey(1)
                                    print('XA=',XA,'YA=',YA,'XB=',XB,'YB=',YB, 'Dist=',dist2, 'Dist_ant=', dist1, h0, '/',2*(iterate**2))

                                    if dist2<TRESHOLDDIST:
                                        frameS=frameC
                                        dist1=dist2
                                        XAsel=XA
                                        YAsel=YA
                                        XBsel=XB
                                        YBsel=YB
                                        founded=True
                                        print('breaked 0 dist founded')
                                        forward=1
                                        break
                                    elif dist2>dist_ant:
                                        founded=True
                                        print('breaked minimo founded')
                                        forward=1
                                        break
                                    elif dist2<dist1:
                                        frameS=frameC
                                        dist1=dist2
                                        XAsel=XA
                                        YAsel=YA
                                        XBsel=XB
                                        YBsel=YB
                                    dist_ant=dist2
                                    dist_ant2=dist_ant
                                    frameAnt=frameC
                                    XAant=XA
                                    YAant=YA
                                    XBant=XB
                                    YBant=YB

                    if not founded:
                        for ang2 in [0]:
                            if founded:
                                break
                            ang2=ang2*(-1)
                            for r2 in np.linspace(0,Rdist, iterate):
                                h0+=1
                                cv_draw_text(frame, (10,10),str(h0)+'/'+str(2*iterate**2))
                                XA=xyL[0][0]+int(r*np.cos(ang))
                                YA=xyL[0][1]+int(r*np.sin(ang))
                                XB=xyL[1][0]+int(r2*np.cos(ang2))
                                YB=xyL[1][1]+int(r2*np.sin(ang2))
                                for i in range(len(frame)):
                                    for n in range(len(frame[0])):
                                        try:
                                            if any(fragL[1][i-YB][n-XB]):
                                                frameC[i][n]=fragL[1][i-YB][n-XB]
                                            else:
                                                picha=picha2 #fuerzo error, picha2 no existe
                                        except:
                                            try:
                                                if any(fragL[0][i-YA][n-XA]):
                                                    frameC[i][n]=fragL[0][i-YA][n-XA]
                                                else:
                                                    picha=picha2 #fuerzo error, picha2 no existe
                                            except:
                                                frameC[i][n]=np.array([0,0,0])

                                dist2=0
                                cant2=1
                                for i in range(len(frame)):
                                    for n in range(len(frame[0])):
                                        if any(frameC[i][n]):
                                            dist2+=norm(frameC[i][n]-frame[i][n])
                                            cant2+=1

                                dist2=dist2/cant2
                                distL.append(dist2)
                                negrofile=[frame.copy()[0]]
                                for col in range(len(frame[0])):
                                    negrofile[0][col]=np.array([0,0,0])
                                cv.imshow('track_points',np.array(list(frameC)+negrofile+list(frame)))
                                cv.waitKey(1)
                                print('XA=',XA,'YA=',YA,'XB=',XB,'YB=',YB, 'Dist=',dist2, 'Dist_ant=', dist1, h0, '/',2*(iterate**2))


                                if dist2<TRESHOLDDIST:
                                    frameS=frameC
                                    dist1=dist2
                                    XAsel=XA
                                    YAsel=YA
                                    XBsel=XB
                                    YBsel=YB
                                    founded=True
                                    print('breaked 0 dist founded')
                                    forward=-1
                                    break
                                elif dist2>dist_ant and dist_ant2>dist_ant:
                                    frameS=frameAnt
                                    XAsel=XAant
                                    YAsel=YAant
                                    XBsel=XBant
                                    YBsel=YBant
                                    dist1=dist_ant
                                    founded=True
                                    print('breaked minimo founded')
                                    forward=-1
                                    break
                                elif dist2<dist1:
                                    frameS=frameC
                                    dist1=dist2
                                    XAsel=XA
                                    YAsel=YA
                                    XBsel=XB
                                    YBsel=YB

                                dist_ant=dist2
                                dist_ant2=dist_ant
                                frameAnt=frameC
                                XAant=XA
                                YAant=YA
                                XBant=XB
                                YBant=YB

        return dist1,XAsel,YAsel,XBsel,YBsel, frameS, forward

#click event function
def click_event(event, x, y, flags, param):
    frame=globals()['frame']
    ANCHO_RECT=globals()['ANCHO_RECT']
    waitselect=globals()['waitselect']
    numselect=globals()['numselect']
    selected_points=globals()['selected_points']
    selected_dist=globals()['selected_dist']
    selected_id=globals()['selected_id']
    if event == cv.EVENT_LBUTTONDOWN:
        if waitselect:
            selected_points.append([x,y])
            selected_dist.append(0)
            selected_id.append(-1)

            waitselect=False
            font = cv.FONT_HERSHEY_SIMPLEX

            print(x,",",y)
            strXY = str(x)+", "+str(y)
            cv_draw_text(frame, (x,y),
                         'o')
            cv_draw_text(frame, (x+20, y+20),
                         strXY)
            strXY = str(x+ANCHO_RECT)+", "+str(y)
            cv_draw_text(frame, (x+ANCHO_RECT,y),
                         'o')
            cv_draw_text(frame, (x+20+ANCHO_RECT, y+20),
                         strXY)
            strXY = str(x+ANCHO_RECT)+", "+str(y+ANCHO_RECT)
            cv_draw_text(frame, (x+ANCHO_RECT,y+ANCHO_RECT),
                         'o')
            cv_draw_text(frame, (x+20+ANCHO_RECT, y+20+ANCHO_RECT),
                         strXY)
            strXY = str(x)+", "+str(y+ANCHO_RECT)
            cv_draw_text(frame, (x,y+ANCHO_RECT),
                         'o')
            cv_draw_text(frame, (x+20, y+20+ANCHO_RECT),
                         strXY)


            cv.imshow("track_points", frame)
            cv.waitKey(1)

    globals()['numselect']+=1
    globals()['waitselect']=waitselect
    globals()['selected_points']=selected_points
    globals()['selected_dist']=selected_dist
    globals()['selected_id']=selected_id
def positive(a):
    if a>=0:
        return a
    else:
        return 0

def mse(img1, img2):
   h, w = img1.shape
   diff = cv.subtract(img1, img2)
   err = np.sum(diff**2)
   mse = err/(float(h*w))
   return mse

N2=0
frames=[]
fragL=[]
def track_manual_points(video_file, quality_level=0.1, max_points=500, screen_region=None, tolerance=5):
    capture = cv.VideoCapture(video_file)
    global n_frames
    n_frames = query_video_properties(video_file)['n_frames']
    print(n_frames)
    successs=[]
    for NN in range(n_frames):

        success0, frame0 = capture.read()
        frame0=frame0[int(len(frame0)/2):]
        successs.append(success0)
        frames.append(frame0)
        if NN==0:
            print(len(frame0), len(frame0[0]), len(frame0[0][0]))
            print(frame0)
    if not successs[-1]:
        print("Error al leer el primer frame del video")
        return None


    for i in range(40):
        N2=n_frames-1-60-40+i
        # Agarrar el proximo frame
        success, frameL = successs[N2], frames[N2]
        cv.imshow("track_points", frameL)
        cv.waitKey(int((1/15)*1000))

    print('PRE FABRICANDO PARTES')

    fragL=[frames[0].copy(), frames[0].copy()]
    globals()['fragL']=fragL
    ANCHO_RECT0=60
    for i in range(len(frames[0])):
        for n in range(len(frames[0][0])):
            if n>689 and n<689+ANCHO_RECT0:
                if i>127 and i<127+ANCHO_RECT0:
                    fragL[0][i][n]=np.array([0,0,0])#frames[0][i][n+ANCHO_RECT0]
                else:
                    fragL[1][i][n]=np.array([0,0,0])  
            else:
                fragL[1][i][n]=np.array([0,0,0])   

                if n>689-4*ANCHO_RECT0 and n<689+ANCHO_RECT0:
                    if i>127 and i<127+ANCHO_RECT0:
                        fragL[0][i][n]=np.array([0,0,0])#frames[0][i][n+ANCHO_RECT0]
                    else:
                        fragL[1][i][n]=np.array([0,0,0])
    
    
    def mseF(img1, img2):

        img1 = cv.cvtColor(img1, cv.COLOR_BGR2GRAY)
        img2 = cv.cvtColor(img2, cv.COLOR_BGR2GRAY)
        h, w = img1.shape
        diff = cv.subtract(img1, img2)
        err = np.sum(diff**2)
        mse = err/(float(h*w))
        return mse

    def mse3(img, imgC):
        mse=0
        cant=0
        for i in range(len(img)):
            for n in range(len(img[0])):
                if any(imgC[i][n]):
                    mse+=norm((img[i][n]-imgC[i][n])/255)
                    cant+=1
        mse=mse/cant
        return mse

    def compose_mse(x,a,b):
        N2=globals()['N2']
        frames=globals()['frames']
        fragL=globals()['fragL']
        xfondo=a
        xbola=b
        frameA = cv.warpAffine(fragL[0], M(xfondo,0), (fragL[0].shape[1], fragL[0].shape[0]))
        frameB = cv.warpAffine(fragL[1], M(xbola,0), (fragL[1].shape[1], fragL[1].shape[0]))
        frameC=cv.add(frameA, frameB)
        mse=mseF(frames[N2], frameC)
        return mse

    def compose_mse2(frame,fragL,a,b):
        xfondo=a
        xbola=b
        frameA = cv.warpAffine(fragL[0], M(xfondo,0), (fragL[0].shape[1], fragL[0].shape[0]))
        frameB = cv.warpAffine(fragL[1], M(xbola,0), (fragL[1].shape[1], fragL[1].shape[0]))
        frameC=cv.add(frameA, frameB)
        mse=mseF(frame, frameC)
        return mse

    def compose_mse3(frame,fragL,a,b):
        xfondo=a
        xbola=b
        frameA = cv.warpAffine(fragL[0], M(xfondo,0), (fragL[0].shape[1], fragL[0].shape[0]))
        frameB = cv.warpAffine(fragL[1], M(xbola,0), (fragL[1].shape[1], fragL[1].shape[0]))
        frameC=cv.add(frameA, frameB)
        mse=mse3(frame, frameC)
        return mse

    def compose(a,b):
        N2=globals()['N2']
        frames=globals()['frames']
        fragL=globals()['fragL']
        xfondo=a
        xbola=b
        frameA = cv.warpAffine(fragL[0], M(xfondo,0), (fragL[0].shape[1], fragL[0].shape[0]))
        frameB = cv.warpAffine(fragL[1], M(xbola,0), (fragL[1].shape[1], fragL[1].shape[0]))
        frameC=cv.add(frameA, frameB)
        return frameC
    '''
    print('REPRODUCIENTO PARTES')
    xfondo=[]
    xbola=[]
    for i in range(40):
        global N2
        N2=n_frames-1-60-40+i
        # Agarrar el proximo frame
        success, frameL = successs[N2], frames[N2]
        x_frame=np.linspace(0,39,40)
        y_frame=np.full(40,0)
        popt, pcov=curve_fit(compose_mse,x_frame,y_frame)
        perr=np.sqrt(np.diag(pcov))

        xfondo+=3*positive(-np.sin(2*np.pi*i/15))
        xbola+=3*(positive(-np.sin(2*np.pi*i/15))*positive(-np.sin(2*np.pi*i/30)))
        frameA = cv.warpAffine(fragL[0], M(xfondo,0), (fragL[0].shape[1], fragL[0].shape[0]))
        frameB = cv.warpAffine(fragL[1], M(xbola,0), (fragL[1].shape[1], fragL[1].shape[0]))
        frameC=cv.add(frameA,frameB)
        cv.imshow("track_points", frameC)
        cv.waitKey(int((1/15)*1000))
    
    '''

    print('comenzando trackeo')
    times = []
    resultA=[]
    resultB=[]
    errresultA=[]
    errresultB=[]
    global selected_points 
    global selected_dist 
    global selected_id 
    selected_points=[]
    selected_dist=[]
    selected_id=[]

    for i in range(40):
        N2=n_frames-1-60-40+i
        times.append((n_frames-1-i)/15)
        if i==0:
            # Agarrar el proximo frame
            global frame
            success, frame = successs[N2], frames[N2]

            if not success:
                print(f"Error al leer el frame nro. {i} del video")
                break
            
            #calling the mouse click event


            global numselect 
            numselect=0
            global ANCHO_RECT 
            ANCHO_RECT=60
            iterate=5
            Rad_movs=15

            global waitselect 
            waitselect=True
            cv.imshow("track_points", frame)
            cv.setMouseCallback("track_points", click_event)
            cv.waitKey(0)

            fragL=[frame.copy(), frame.copy()]
            for i in range(len(frame)):
                for n in range(len(frame[0])):
                    if n>selected_points[0][0] and n<selected_points[0][0]+ANCHO_RECT:
                        if i>selected_points[0][1] and i<selected_points[0][1]+ANCHO_RECT:
                            fragL[0][i][n]=frame[i][n+ANCHO_RECT]
                        else:
                            fragL[1][i][n]=np.array([0,0,0])  
                    else:
                        fragL[1][i][n]=np.array([0,0,0])   

            resultA.append(0)
            resultB.append(0)#selected_points[0][0])

        else:
            # Agarrar el proximo frame
            success, frame = successs[N2], frames[N2]

            if not success:# or len(prev_points)==1:
                print(f"Error al leer el frame nro. {i} del video")
                break
            mse0=999
            dela=0
            delb=0
            for xa in np.linspace(0,15,16):
                for xb in np.linspace(0,15,16):
                    mse1=compose_mse3(frame,fragL,int(resultA[-1]+xa),int(resultB[-1]+xb))
                    #mse1=compose_mse2(frame,fragL,int(resultA[-1]+xa),int(resultB[-1]+xb))

                    if mse1<mse0:
                        mse0=mse1
                        dela=xa
                        delb=xb

            resultA.append(resultA[-1]+dela)
            resultB.append(resultB[-1]+delb)

            print('frame ',i,'/',40, ' resultados - fondo:', resultA[-1], 'bola:',resultB[-1])
            frameC=compose(resultA[-1], resultB[-1])
            cv.imshow("track_points", frameC)
            cv.waitKey(int((1/15)*1000))


            #dist1,XAsel,YAsel,XBsel,YBsel, frameC,forward=fit_compose2_sum(frame, [[XAsel,YAsel],[XBsel,YBsel]], Rad_movs,fragL, iterate, False,forward)
            #resultA.append([XAsel,YAsel])
            #resultB.append([XBsel+selected_points[0][0],YBsel+selected_points[0][1]])

    cv.destroyAllWindows()

    return times, resultA,resultB



#ruta = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\40_60 laser 5.2 mW.avi"
ruta1 = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\Arrastre_muestraE_"
ruta2=".avi"
files=['1']#,'3','2']#,'B']
dens=['30%']#,'30%','30%']#,'40%']
listcant=[5]#,2,0]
colors=['r','b','g','y','c','m']

Rad=4.5e-6
NEFECT=0.0014854258003362366
errNEFECT=6.718194656138224e-06

converpxtom=0.000000094339622

vels_max=[]
errvmax=0.0027e-5
for file in files:
    ruta=ruta1+file+ruta2
    time1,xprom,x= track_manual_points(ruta, quality_level=0.10, max_points=10, screen_region=None, tolerance=5)
    vprom=[]
    vx=[]
    for i in range(len(xprom)):
        if i==0:
            vprom.append(0)
            vx.append(0)
        else:
            vprom.append(abs((xprom[i]-xprom[i-1])*converpxtom/(1/15)))
            vx.append(abs((x[i]-x[i-1])*converpxtom/(1/15)))

    tprom=time1
    plt.figure(figsize=(10,6))
    plt.plot(time1,vx,'-o',ms=3,color=(np.random.random(),np.random.random(),np.random.random()), label='Objetivo Pinza')#,label=str(ind2)+'(%s)'%file)
    

    maxind, xmax, ymax, rest=find_max_ancho(tprom,vprom,10,0,0,0.5e-5,0)#deltancho=0, ind0=0,ymin=0.5e-5, ymax=10e-5, expectedpeaks=0)
    print('máximos vprom', xmax, ymax)
    vels_max.append(max(vprom))
    
    vmax=sum(vels_max)/len(vels_max)
    plt.title('Arrastre muestra E caso %s, v_max=%.3f e-5 m/s'%(file,max(vprom)*1e5) + '\nFuerza máxima entre valores = ('+str(6*np.pi*Rad*NEFECT*min(vels_max))+ ';'+ str(6*np.pi*Rad*NEFECT*max(vels_max))+') N'+'\nFuerza máxima prom calculada = ('+str(6*np.pi*Rad*NEFECT*vmax)+'+-'+str(np.sqrt((6*np.pi*Rad*errNEFECT*vmax)**2+(6*np.pi*Rad*NEFECT*errvmax)**2))+') N')
    plt.plot(xmax,ymax,'ob',ms=4,label='promedio maxs(%s)'%file)
    plt.plot(tprom,vprom,'-b',linewidth=3,label='promedio (%s)'%file)

    plt.xlabel('Tiempo (s)')
    plt.ylabel('Velocidad (m/s)')
    plt.grid()
    plt.legend()
    plt.savefig('Ajuste_mov_arrastre_E_compar2_file_%s.png'%file)
    plt.show()

print('\n\n resultado v_max= (',vmax,'+-',errvmax,') m/s')

print('Fuerza máxima prom calculada = (',6*np.pi*Rad*NEFECT*vmax, '+-', np.sqrt((6*np.pi*Rad*errNEFECT*vmax)**2+(6*np.pi*Rad*NEFECT*errvmax)**2),') N')

print('Fuerza máxima entre valores = (',6*np.pi*Rad*NEFECT*min(vels_max), ';', 6*np.pi*Rad*NEFECT*max(vels_max),') N')

'''

T=286.15
Kb=1.380649E-23
R=4.4E-6
a=0.2122065907
A=T*Kb*a/R
popt={}
perr={}
plt.figure(figsize=(10,6))
keysl=list(times.keys())
for key in keysl:
    color=colors[keysl.index(key)]
    x,y=times[key],r2Tarr[key]
    popt[key], pcov=curve_fit(lineal, x,y)
    perr[key]=np.sqrt(np.diag(pcov))
    xteo=np.linspace(x[0],x[-1],200)
    yteo=lineal(xteo, popt[key][0], popt[key][1])
    print('caso '+key+':  pendiente= (',popt[key][0],'+-',perr[key][0],') ; offset= (',popt[key][1],'+-',perr[key][1],')')
    print('n_effectivo = (',A/popt[key][0],'+-', (A/(popt[key][0]**2))*perr[key][0],') \n \n')
    
    plt.plot(x,y,'o%s'%color,ms=2,label=key+' '+dens[keysl.index(key)])
    plt.plot(xteo,yteo,'-%s'%color,label='ajuste: '+key+' '+dens[keysl.index(key)])
plt.xlabel('Tiempo (s)')
plt.ylabel('R^2')
plt.grid('R^2')
plt.legend()
plt.savefig('mov_brouwneano_ajuste_compar.png')
plt.show()

#%%
#Esto es para trabajar con los datos que me devuelva el algoritmo 


# Si las particulas son grandes el algoritmo de trackeo toma michos puntos significativos por particula.
# Esto agrupa los puntos trackeados en clusters y los promedia para obtener la trayectoria real de las particulas.
def process_points(points: List[np.ndarray], original_file, threshold=5, make_plot=False):
    def capture_time(p, t):
        return [[p[0][t], p[1][t]]]

    clustering_data = []
    for p in points:
        if len(p[0]) < 100:
            continue
        clustering_data += capture_time(p, 0)

    clustering_data = np.asarray(clustering_data)
    z = cluster.ward(pdist(clustering_data))
    n = cluster.fcluster(z, t=50, criterion='distance')
    n_clusters = np.max(n)

    if make_plot:
        plt.figure(1)

    cluster_indices = []
    for i in range(n_clusters+1):
        if not i in n:
            continue
        indices = np.abs(n - i)
        indices = np.where(indices == indices.min())[0]
        cluster_indices.append(indices)

        if make_plot:
            x, y = np.swapaxes(clustering_data[n == i], 0, 1)
            if len(x) < threshold:
                continue
            plt.plot(x, y, ".--")

    if make_plot:
        plt.xlim(0, 1280)
        plt.ylim(0, 1024)
        _, img = cv.VideoCapture(original_file).read()
        plt.imshow(img)
        plt.show()

    result = [None] * len(cluster_indices)
    for i, indices in enumerate(cluster_indices):
        max_len = np.max([len(points[k][0]) for k in indices])
        temp = [None] * len(indices)
        for j, n in enumerate(indices):
            l = max_len - len(points[n][0])
            temp[j] = np.pad(points[n], ((0, 0), (0, l)), constant_values=(0))
        temp = np.asarray(temp, dtype=float)
        result[i] = np.mean(temp, axis=0)

    if make_plot:
        plt.figure(1)
        for t in result:
            plt.plot(t[0], t[1])
        plt.show()

    for t in result:
        dx = np.abs(np.diff(t[0]))
        dy = np.abs(np.diff(t[1]))
        dr2 = dx**2 + dy**2
        mean_dr2 = np.mean(dr2)
        std_dr2 = np.std(dr2)
        index = np.where(dr2 > mean_dr2 + 20 * std_dr2)[0]
        if len(index) != 0 and make_plot:
            plt.figure(1)
            plt.plot(t[0][index[0]:], t[1][index[0]:], "-.", color="slateblue")
            plt.plot(t[0][index[0]:], t[1][index[0]:], "-.", color="orange")
            plt.show()

    return result

procesados = process_points(lista, ruta)

#%%
# esto es para seguir procesando si es que tengo algunas cosas extra
proc = process_points(procesados, ruta)
proce =  process_points(proc, ruta)

#%%

#Quiero ver que data me esta guardando en la lista y asi decidir cuales son las listas que me interesan
for i in range(0, len(lista)):
    plt.figure(1)
    plt.plot(lista[i][0], lista[i][1])
    plt.show()
    
for i in range(0, len(proce)):
    plt.figure(2)
    plt.plot(proce[i][0], proce[i][1])
    plt.show()
    
for i in range(0, len(proc)):
    plt.figure(3)
    plt.plot(proc[i][0], proc[i][1])
    plt.show()
    
for i in range(0, len(procesados)):
    plt.figure(4)
    plt.plot(procesados[i][0], procesados[i][1])
    plt.show()
#%%
#aca analizo uno por uno que listas son, voy cambiando el k y lo comparo con la figura(4) (o la que este analizando)
plt.figure(5)
k = 4
plt.plot(procesados[k][0], procesados[k][1])
plt.xlim(0, 1300)
plt.ylim(0, 1024)
plt.show()

#%%
#Una vez que elija que data guardar lo guardo con pandas
#para guardar los datos 
df = pd.DataFrame(lista)
df.to_csv('datos.csv', index = False)

for i in range(3,5):
    df_procesados = pd.DataFrame(procesados[i])
    df_procesados.to_csv(f'procesados {i}.csv', index = False)

hola = pd.read_csv('procesados 1.csv') #para abrir los datos

'''