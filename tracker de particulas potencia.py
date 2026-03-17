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



main1=False
main2=False
main3=False
main4=True
'''

def appendplot(file, x,y,rounder):
    b=open(file,'r').read()
    listb=b.split('\n')[:-1]

    listc=[]
    for elem in listb:
        listc.append([])
        prev=elem.split(',')
        for eli in prev:
            listc[-1].append(float(eli))

    prelen0=len(listc)
    prelen1=len(listc[0])
    for i in range(len(x)):
        if i<prelen0:
            listc[i].append(round(x[i],rounder))
            listc[i].append(round(y[i],rounder))
        else:
            listc.append([])
            for n in range(prelen1):
                listc[i].append(0)

            listc[i].append(round(x[i],rounder))
            listc[i].append(round(y[i],rounder))

    open(file,'w').close()

    b=open(file,'w')
    for fila in range(len(listc)):
        for col in range(len(listc[fila])):
            if col!=0:
                b.write(',')
            b.write('%f'%round(listc[fila][col],rounder))
            if col == len(listc[fila])-1:
                b.write('\n')
    b.close()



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
    
def mkdir(path, *args, **kwargs):
    try:
        os.makedirs(path, *args, **kwargs)
    except FileExistsError:
        pass

def mean(a):
    return sum(a)/len(a)
def lineal(x, a, b):
    return b*(x**2)+a*x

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


#click event function
def click_event2(event, x, y, flags, param):
    image=globals()['image']
    waitselect=globals()['waitselect']
    waitselect2=globals()['waitselect2']
    numselect=globals()['numselect']
    selected_points=globals()['selected_points']
    selected_dist=globals()['selected_dist']
    selected_id=globals()['selected_id']
    filetempname=globals()['filetempname']

    if event == cv.EVENT_LBUTTONDOWN:
        if x>0 and x<300:
            if y>0 and y<120:
                waitselect=False
        elif x>0 and x<300:
            if y>120:
                waitselect2=False
        if waitselect:
            selected_points.append([x,y])
            fi=open(filetempname, 'a')
            fi.write('%i,%i\n'%(x,y))
            fi.close()
            print(x,",",y)
            strXY = str(x)+", "+str(y)

            font = cv.FONT_HERSHEY_SIMPLEX
            cv_draw_text(image, (x, y),
                         strXY)
            cv.imshow("track_points", image)

    globals()['waitselect2']=waitselect2
    globals()['waitselect']=waitselect
    globals()['selected_points']=selected_points
    globals()['selected_dist']=selected_dist
    globals()['selected_id']=selected_id


#click event function
def click_event(event, x, y, flags, param):
    image=globals()['image']
    waitselect=globals()['waitselect']
    waitselect1=globals()['waitselect1']
    selected_points=globals()['selected_points']
    selected_balls=globals()['selected_balls']
    selected_dist=globals()['selected_dist']
    selected_id=globals()['selected_id']
    if event == cv.EVENT_LBUTTONDOWN:
        if x>0 and x<300:
            if y>0 and y<120:
                if waitselect1:

                    waitselect1=False
                else:

                    waitselect=False
        if waitselect1:

            print(x,",",y)
            selected_points.append([x,y])
            selected_balls+=1
            selected_dist.append(0)
            selected_id.append(-1)
            font = cv.FONT_HERSHEY_SIMPLEX
            strXY = str(x)+", "+str(y)+'*'
            cv_draw_text(image, (x+20, y+20),
                         strXY)
            cv.imshow("track_points", image)

        elif waitselect:

            print(x,",",y)
            selected_points.append([x,y])
            selected_dist.append(0)
            selected_id.append(-1)
            font = cv.FONT_HERSHEY_SIMPLEX
            strXY = str(x)+", "+str(y)
            cv_draw_text(image, (x+20, y+20),
                         strXY)
            cv.imshow("track_points", image)

    globals()['waitselect1']=waitselect1
    globals()['waitselect']=waitselect
    globals()['selected_balls']=selected_balls
    globals()['selected_points']=selected_points
    globals()['selected_dist']=selected_dist
    globals()['selected_id']=selected_id

def track_manual_points(video_file, quality_level=0.1, max_points=500, screen_region=None, tolerance=5):
    capture = cv.VideoCapture(video_file)
    n_frames = query_video_properties(video_file)['n_frames']
    print(n_frames)
    successs, frames=[],[]
    for NN in range(n_frames):
        success0, frame0 = capture.read()
        successs.append(success0)
        frames.append(frame0)
    if not successs[-1]:
        print("Error al leer el primer frame del video")
        return None
    prev_frame_gray = cv.cvtColor(frames[-1], cv.COLOR_BGR2GRAY)
    prev_points = cv.goodFeaturesToTrack(
        prev_frame_gray, maxCorners=500, minDistance=7, blockSize=7, qualityLevel=quality_level)
    n_points = len(prev_points)
    line_colors = np.random.randint(0, 255, (n_points, 3))
    mask = np.zeros_like(frames[-1])
    lk_params = dict(winSize=(15, 15),
                     maxLevel=2,
                     criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))
    point_holder = [prev_points[:, 0]]
    result = []
    global selected_points 
    global selected_dist 
    global selected_id 
    selected_points=[]
    selected_dist=[]
    selected_id=[]
    tracked_points=[]
    
    global waitselect2 
    waitselect2=True

    for i in range(n_frames):

        N2=n_frames-1-i
        # Agarrar el proximo frame
        success, frame = successs[N2], frames[N2]
        if not success:
            print(f"Error al leer el frame nro. {i} del video")
            break
        
        mask = cv.line(mask, (0, 0),
                       (1, 1), line_colors[0].tolist(), 2)
        global image

        image = cv.add(frame, mask)
        cv_draw_text(image, (20, 20),
                     f'tracked points: {len(tracked_points)}')

        #cv_draw_text(image, (20, 80),
        #             'CLICK AQUI PARA TERMINAR')
        #cv_draw_text(image, (20, 100),
        #             ' (Y LUEGO CERRAR LA VENTANA A MANO CON "X" DE LA ESQUINA)')
        #cv_draw_text(image, (20, 150),
        #             'seleccione los puntos a trackear (¡PRIMERO LA SUJETADA POR LA PINZA!)')
        cv.imshow("track_points", image)
        cv.setMouseCallback("track_points", click_event2)

        #calling the mouse click event
        global waitselect 
        waitselect=True
        global numselect 
        numselect=0
        selected_points=[]
        while waitselect:
            cv.waitKey(0)
            globals()['numselect']+=1
        tracked_points=selected_points
        if len(result)==0:
            for elem in range(len(tracked_points)):
                result.append([[tracked_points[elem][0]],[tracked_points[elem][1]]])

        else:
            for elem in range(len(tracked_points)):
                result[elem][0].append(tracked_points[elem][0])
                result[elem][1].append(tracked_points[elem][1])
        if waitselect2==False:
            break



        prev_tracked_points=tracked_points
    cv.destroyAllWindows()
    return result



def track_selected_points(video_file, quality_level=0.1, max_points=500, screen_region=None, tolerance=5, show=True):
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
    print('len ph',n_points)
    line_colors = np.random.randint(0, 255, (n_points, 3))
    mask = np.zeros_like(prev_frame)
    lk_params = dict(winSize=(15, 15),
                     maxLevel=2,
                     criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))
    point_holder = [prev_points[:, 0]]
    #print('point holder0:', point_holder)
    result = []
    global selected_points 
    global selected_dist 
    global selected_id 
    selected_points=[]
    selected_dist=[]
    selected_id=[]
    for i in range(n_frames):
        if i==0:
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
            global image
            image = cv.add(frame, mask)
            cv_draw_text(image, (20, 20),
                         f'tracked points: {len(tracked_points)}')

            cv_draw_text(image, (20, 80),
                         'CLICK AQUI PARA CONTINUAR')
            cv_draw_text(image, (20, 100),
                         ' (Y LUEGO CERRAR LA VENTANA A MANO CON "X" DE LA ESQUINA)')
            cv_draw_text(image, (20, 150),
                         'seleccione los puntos a Objetivo(*) o Libres')
            cv.imshow("track_points", image)


            #calling the mouse click event
            cv.setMouseCallback("track_points", click_event)
            global waitselect 
            waitselect=True
            global waitselect1
            waitselect1=True
            global selected_balls
            selected_balls=0
            while waitselect:
                cv.waitKey(0)
            selec_id_balls=np.full(selected_balls,-1)
            #print('status', status)
            for n in range(len(selected_points)):
                for i in range(len(prev_tracked_points)):
                    if selected_id[n]==-1:
                        if norm(np.array(prev_tracked_points[i][0])-np.array(selected_points[n]))<50:
                            selected_dist[n]=norm(np.array(prev_tracked_points[i][0])-np.array(selected_points[n]))
                            selected_id[n]=i
                            if n+1<=selected_balls:
                                selec_id_balls[n]=i

                    else:
                        if norm(np.array(prev_tracked_points[i][0])-np.array(selected_points[n]))<selected_dist[n]:
                            selected_dist[n]=norm(np.array(prev_tracked_points[i][0])-np.array(selected_points[n]))
                            selected_id[n]=i
                            if n+1<=selected_balls:
                                selec_id_balls[n]=i

        else:
            # Agarrar el proximo frame
            success, frame = capture.read()
            if not success:
                print(f"Error al leer el frame nro. {i} del video")
                break
            try:
                frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                points, _, _ = cv.calcOpticalFlowPyrLK(
                    prev_frame_gray, frame_gray, prev_points, None, **lk_params)
                points_reverse, _, _ = cv.calcOpticalFlowPyrLK(
                    frame_gray, prev_frame_gray, points, None, **lk_params)
                status = abs(points-points_reverse).reshape(-1, 2).max(-1) < tolerance
            except:
                print(f"Error al leer el frame nro. {i} del video!!")
                break
            

            tracked_points = points[status]
            prev_tracked_points = prev_points[status]
            line_colors = line_colors[status]

            if show:
                for j, (current, prev) in enumerate(zip(tracked_points, prev_tracked_points)):
                    if j in selected_id:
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
    return result, selected_id, selec_id_balls

def track_points(video_file, quality_level=0.1, max_points=500, screen_region=None, tolerance=5, show=True):
    capture = cv.VideoCapture(video_file)
    n_frames = query_video_properties(video_file)['n_frames']
    print(n_frames)
    success, prev_frame = capture.read()
    prev_frame = prev_frame[200:]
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
        try:
            frame = frame[200:]
        except:
            print(f"Error al leer el frame nro. {i} del video")
            break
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
        if show:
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

def show_points(video_file, puntos, quality_level=0.1, max_points=500, screen_region=None, tolerance=5):
    capture = cv.VideoCapture(video_file)
    n_frames = query_video_properties(video_file)['n_frames']
    print(n_frames)
    success, prev_frame = capture.read()
    prev_frame = prev_frame[200:]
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
        if i==0:
            # Agarrar el proximo frame
            success, frame = capture.read()
            try:
                frame = frame[200:]
            except:
                print(f"Error al leer el frame nro. {i} del video")
                break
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

            tracked_points=tracked_points[puntos]
            prev_tracked_points=prev_tracked_points[puntos]
            line_colors=line_colors[puntos]
            points=points[puntos]
            point_holder=[point_holder[-1][puntos]]
            status=status[puntos]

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
        else:
            # Agarrar el proximo frame
            success, frame = capture.read()
            try:
                frame = frame[150:]
            except:
                print(f"Error al leer el frame nro. {i} del video")
                break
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



colors=['r','b','g','y','c','m']
days=['1','2']

dens_str={'0':'0%','E':'10%','D':'20%','C':'30%','B':'40%'}
dens={'0':0,'E':10,'D':20,'C':30,'B':40}

muestras_list=list(dens_str.keys())
converpxtom=0.000000094339622

print(muestras_list)



muestra,neff, errneff=np.loadtxt('result_tracker_completo_neff.txt', skiprows=1, delimiter=',',unpack=True)
neff_dict={}
dens_1={}
for key in dens.keys():
    dens_1[dens[key]]=key
for i, muest in enumerate(muestra):
    neff_dict[dens_1[muest]]=[neff[i], errneff[i]]


print('neff:', neff_dict)



#ruta = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\40_60 laser 5.2 mW.avi"
ruta1 = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\arrastre_agua_45um\\"

os.chdir(ruta1)
files=os.listdir()
print('empieza arrastre por potencias...',files)
mincant=100


Rad=4.5e-6


converpxtom=0.000000094339622

vels_max=[]
errvmax=0.0027e-5

Fuerzas={}
Fuerzas_tot={}
h1=0
for file in files:
    try:
        h1+=1
        if file.find('mW')>-1:
            print('file',file)
            plt.figure(figsize=(10,6))
            toler=5

            muestra=file[10]
            muestra_caso=file[-5]
            watts=int(file[21:-8])

            if h1 in [0]:
                
                #proceso alternativo

                
                USEDBALL=0
                select=1/137
            else:

                filetempname='02_muestra'+muestra+'_'+str(watts)+'mW_'+muestra_caso+'.avi'
                print('\n\n ','start file...',filetempname)
                readed=False
                try: 

                    list0 =np.loadtxt(filetempname,delimiter=',')
                    list0=np.transpose(list0)
                    readed=True
                    lista=[]
                    USEDBALL=0
                    promballs=False
                    for b in range(len(list0)):

                        if int(b/2)==b/2:
                            pass
                        else:
                            if not any(np.array(list0[b])-np.full(len(list0[b]),-10)):
                                promballs=True
                                continue
                            else:

                                lista.append([[],[]])
                                lista[int(b/2)][0].append(lista0[b-1])
                                lista[int(b/2)][1].append(lista0[b])
                                if not promballs:
                                    USEDBALL+=1
                    print('readed OK')

                except:

                    print('readed NOT')
                    lista0,select,USEDBALL0 = track_selected_points(file, quality_level=0.10, max_points=10, screen_region=None, tolerance=toler, show=True)
                    
                    
                    lista=[]
                    USEDBALL=0
                    for b in USEDBALL0:
                        lista.append(lista0[b])
                        USEDBALL+=1
                    H0=0    
                    for b in select:
                        if b not in USEDBALL0:
                            try:
                                H0+=1
                                lista.append(lista0[b])
                            except:
                                H0+=1
                                print('error b not in lista0?', H0, '/', len(select)-USEDBALL)

            if select==1/137:
                color=colors[muestras_list.index(muestra)]
                h0=0
                l0=1
                time_ppal=[]
                v_ppal=[]
                for elem in range(len(lista)):
                    if len(lista[elem][0])>l0:
                        h0=elem
                        l0=len(lista[elem][0])


                vprom=np.zeros(len(lista[h0][0]))

                for ind2 in range(len(lista)):

                    vx=[]
                    time1=[]
                    for ind in range(len(lista[ind2][0])):
                        if ind>0:
                            if ind<len(lista[ind2][0]):
                                vx.append(abs((lista[ind2][0][ind]-lista[ind2][0][ind-1])*converpxtom/(1/15)))
                                time1.append(ind*1/15)
                        else:
                            vx.append(0)
                            time1.append(0)
                    

                    if ind2!=USEDBALL:
                        if len(vx)>=len(lista[h0][0]):
                            vprom+=np.array(vx[:len(lista[h0][0])])
                        else:
                            vprom+=vx+list(np.zeros(len(lista[h0][0])-len(vx)))
                        #plt.plot(time1,vx,'-o',ms=1,color=(np.random.random(),np.random.random(),np.random.random()))#,label=str(ind2)+'(%s)'%file)

                    else:
                        time_ppal=time1
                        v_ppal=vx
                        plt.plot(time1,vx,'-o',ms=3,color=(np.random.random(),np.random.random(),np.random.random()), label='Objetivo Pinza')#,label=str(ind2)+'(%s)'%file)
                        #else:
                        #    plt.plot(time1,vx,'-o',ms=1,color=(np.random.random(),np.random.random(),np.random.random()))#,label=str(ind2)+'(%s)'%file)
                vprom/=len(lista)
                tprom=time1[:len(lista[h0][0])]

                #a_obj=[]
                #for i in range(len(v_ppal)):
                #    if i==0:
                #        a_obj.append(0)
                #    else:
                #        a_obj.append((v_ppal[i]-v_ppal[i-1])/(1/15))

                         
                maxind, xmax, ymax, rest=v_ppal.index(max(v_ppal)),time_ppal[v_ppal.index(max(v_ppal))],(vprom[v_ppal.index(max(v_ppal))]+vprom[v_ppal.index(max(v_ppal))+1]+vprom[v_ppal.index(max(v_ppal))-1])/3,0
                print('máximos vprom', xmax, ymax,neff_dict[muestra])
                vels_max.append(max(v_ppal))
                title='Arrastre muestra '+muestra+' v_max=%.3f e-5 m/s'%(ymax*1e5)+' Fuerza v_max = '+str(6*np.pi*Rad*neff_dict[muestra][0]*ymax)
                #if xmax > 0.:
                #    title+= '\nFuerza máxima estimada punto calc. = ('+str(6*np.pi*Rad*neff_dict[muestra][0]*v_ppal[maxind])+') N'
                #    if muestra in Fuerzas.keys():
                #        Fuerzas[muestra][0]+=6*np.pi*Rad*neff_dict[muestra][0]*v_ppal[maxind]
                #        Fuerzas[muestra][1]+=1
                #    else:
                #        Fuerzas[muestra]=[6*np.pi*Rad*neff_dict[muestra][0]*v_ppal[maxind],1]
                #else:

                if muestra in Fuerzas.keys():
                    Fuerzas[muestra][0]+=6*np.pi*Rad*neff_dict[muestra][0]*ymax
                    Fuerzas[muestra][1]+=1
                else:
                    Fuerzas[muestra]=[6*np.pi*Rad*neff_dict[muestra][0]*ymax,1]

                #vmax=sum(vels_max)/len(vels_max)
                plt.plot(xmax,ymax,'ob',ms=4,label='Punto calculo F')
                print(len(tprom),len(vprom))
                plt.plot(tprom,vprom,'-b',linewidth=3,label='promedio (%s)'%file)
                plt.title(title,fontsize=12)
                plt.xlabel('Tiempo (s)')
                plt.ylabel('Velocidad (m/s)')
                plt.grid()
                plt.legend()
                plt.savefig('arrastre_%s_compar_file_%s.png'%(muestra,muestra_caso))
                plt.show()
            else:

                color=colors[muestras_list.index(muestra)]
                h0=0
                l0=1
                time_ppal=[]
                v_ppal=[]
                for elem in range(len(lista)):
                    if len(lista[elem][0])>l0:
                        h0=elem
                        l0=len(lista[elem][0])

                if readed:
                    vprom=np.zeros(len(lista[h0][0]))
                    print('emp',len(lista), USEDBALL)
                    for ind2 in range(len(lista)):

                        vx=lista[ind2][1]
                        time1=lista[ind2][0]


                        if ind2>USEDBALL-1:
                            if len(vx)>=len(lista[h0][0]):
                                vprom+=np.array(vx[:len(lista[h0][0])])
                            else:
                                vprom+=vx+list(np.zeros(len(lista[h0][0])-len(vx)))
                            #plt.plot(time1,vx,'-o',ms=1,color=(np.random.random(),np.random.random(),np.random.random()))#,label=str(ind2)+'(%s)'%file)

                        else:
                            #print('used len comp',len(vx),len(v_ppal), v_ppal)
                            if len(v_ppal)==0:
                                first=True
                            else:
                                first=False
                            if len(vx)>len(v_ppal):
                                time_ppal=time1
                                v_ppal=vx
                            if first:
                                plt.plot(time1,vx,'-o',ms=3,color=(np.random.random(),np.random.random(),np.random.random()), label='Objetivo Pinza')#,label=str(ind2)+'(%s)'%file)
                            else:
                                plt.plot(time1,vx,'-o',ms=3,color=(np.random.random(),np.random.random(),np.random.random()))#,label=str(ind2)+'(%s)'%file)
                            #else:
                            #    plt.plot(time1,vx,'-o',ms=1,color=(np.random.random(),np.random.random(),np.random.random()))#,label=str(ind2)+'(%s)'%file)
                    vprom/=len(lista)-USEDBALL
                    tprom=np.linspace(0,(len(vprom)-1)*(1/15),len(vprom))

                else:
                    vprom=np.zeros(len(lista[h0][0]))
                    #print('emp',len(lista), USEDBALL)
                    for ind2 in range(len(lista)):

                        vx=[]
                        time1=[]
                        for ind in range(len(lista[ind2][0])):
                            if ind>0:
                                if ind<len(lista[ind2][0]):
                                    vx.append(abs((lista[ind2][0][ind]-lista[ind2][0][ind-1])*converpxtom/(1/15)))
                                    time1.append(ind*1/15)
                            else:
                                vx.append(0)
                                time1.append(0)


                        if ind2==0:
                            fi=open(filetempname,'w')
                            for b in range(len(time1)):
                                fi.write('%.8f,%.8f\n'%(time1[b],vx[b]))
                            fi.close()
                        else:
                            if ind2==USEDBALL-1:
                                appendplot(filetempname,time1,vx,8)
                                appendplot(filetempname,list(np.full(len(time1),-10)),list(np.full(len(vx),-10)),8)
                            else:
                                appendplot(filetempname,time1,vx,8)
                            

                        if ind2>USEDBALL-1:
                            if len(vx)>=len(lista[h0][0]):
                                vprom+=np.array(vx[:len(lista[h0][0])])
                            else:
                                vprom+=vx+list(np.zeros(len(lista[h0][0])-len(vx)))
                            #plt.plot(time1,vx,'-o',ms=1,color=(np.random.random(),np.random.random(),np.random.random()))#,label=str(ind2)+'(%s)'%file)

                        else:
                            #print('used len comp',len(vx),len(v_ppal), v_ppal)
                            if len(v_ppal)==0:
                                first=True
                            else:
                                first=False
                            if len(vx)>len(v_ppal):
                                time_ppal=time1
                                v_ppal=vx

                            if first:
                                plt.plot(time1,vx,'-o',ms=2,color=(np.random.random(),np.random.random(),np.random.random()), label='Objetivo Pinza')#,label=str(ind2)+'(%s)'%file)
                            else:
                                plt.plot(time1,vx,'-o',ms=2,color=(np.random.random(),np.random.random(),np.random.random()))#,label=str(ind2)+'(%s)'%file)
                    vprom/=len(lista)-USEDBALL
                    tprom=np.linspace(0,(len(vprom)-1)*(1/15),len(vprom))

                #a_obj=[]
                #for i in range(len(v_ppal)):
                #    if i==0:
                #        a_obj.append(0)
                #    else:
                #        a_obj.append((v_ppal[i]-v_ppal[i-1])/(1/15))

                try:
                    maxind, xmax, ymax, rest=v_ppal.index(max(v_ppal)),time_ppal[v_ppal.index(max(v_ppal))],(vprom[v_ppal.index(max(v_ppal))]+vprom[v_ppal.index(max(v_ppal))+1]+vprom[v_ppal.index(max(v_ppal))-1])/3,0
                       
                    print('máximos vprom', xmax, ymax,neff_dict[muestra])
                    vels_max.append(max(v_ppal))
                    title='Arrastre potencia '+str(watts)+' mW'+' Fuerza v_max = '+str(6*np.pi*Rad*neff_dict[muestra][0]*ymax)
                    #if xmax > 0.:
                    #    title+= '\nFuerza máxima estimada punto calc. = ('+str(6*np.pi*Rad*neff_dict[muestra][0]*v_ppal[maxind])+') N'
                    #    if muestra in Fuerzas.keys():
                    #        Fuerzas[muestra][0]+=6*np.pi*Rad*neff_dict[muestra][0]*v_ppal[maxind]
                    #        Fuerzas[muestra][1]+=1
                    #    else:
                    #        Fuerzas[muestra]=[6*np.pi*Rad*neff_dict[muestra][0]*v_ppal[maxind],1]
                    #else:

                    if watts in Fuerzas.keys():
                        Fuerzas[watts][0]+=6*np.pi*Rad*neff_dict[muestra][0]*ymax
                        Fuerzas[watts][1]+=1
                    else:
                        Fuerzas[watts]=[6*np.pi*Rad*neff_dict[muestra][0]*ymax,1]

                    #vmax=sum(vels_max)/len(vels_max)
                    plt.plot(xmax,ymax,'or',ms=4,label='Punto calculo F')
                    print(len(tprom),len(vprom))
                    plt.plot(tprom,vprom,'-b',linewidth=3,label='promedio (%s)'%file)
                    plt.title(title,fontsize=12)
                    plt.xlabel('Tiempo (s)')
                    plt.ylabel('Velocidad (m/s)')
                    plt.grid()
                    plt.legend()
                    plt.savefig('%imW_arrastre_%s_compar_file_%s.png'%(watts,muestra,muestra_caso))
                    plt.show()
                except:
                    plt.close('all')
                    print('archivo sin resultado por error',filetempname)
    except:
        print('FILE SKIP')
        continue




print(Fuerzas)
'''


def lineal(x,a,b):
    return a+x*b


xwatts, YFuerzas=[10, 11, 12,5, 6, 8],[3.891752579637842,2.9974427760367556,4.71125,1.1443157252843553,1.839482278602588,2.7962795041710473]
xwatts=list(np.array(xwatts)*2.42/12)

popt, pcov=curve_fit(lineal, xwatts, YFuerzas)
perr=np.sqrt(np.diag(pcov))

xteo=np.linspace(min(xwatts),max(xwatts),int(10*(max(xwatts)-min(xwatts)))+1)
yteo=lineal(xteo,popt[0],popt[1])
print(xwatts)
print(xteo[-11:])
plt.figure(figsize=(10,6))

desv_est=0
c_desv=0
for i in range(len(xwatts)):
    desv_est+=(YFuerzas[i]-yteo[list(xteo).index(xwatts[i])])**2#.index(round(xwatts[i],8))])**2
    c_desv+=1
desv_est=np.sqrt(desv_est/c_desv)
errYf=np.full(len(YFuerzas), desv_est)

plt.errorbar(xwatts, YFuerzas,yerr=errYf,fmt='ob', ms=3, label='Datos')
plt.plot(xteo, yteo, '-r', label='Ajuste')
plt.xlabel('Potencia (mW)')
plt.ylabel('Fuerza (pN)')
plt.legend()
plt.grid()
plt.savefig('result_fuerzas_potencia.png')
plt.show()


print('Pendiente de variación Fuerza (',popt[1], '+-', perr[1], ') [pN/mW]', 'offset:', '(',popt[0], '+-', perr[0], ') pN')
print('Desviación estandar ',desv_est, '(Error promedio para valores de Fuerza obtenidos)', c_desv)