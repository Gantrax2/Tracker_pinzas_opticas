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
main2=True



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

            #print(x,",",y)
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

            #print(x,",",y)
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
                print('res temp len', len(result), 'frame',i) 
            else:
                point_holder.append(points[:, 0])
                print('res temp2 len', len(result), 'frame',i) 
    cv.destroyAllWindows()
    point_holder = np.array(point_holder)
    print(len(point_holder),len(point_holder[0]))
    point_holder = np.swapaxes(point_holder, 0, 1)
    try:
        point_holder = np.swapaxes(point_holder, 1, 2)
        result += point_holder.tolist()
    except:
        print('error, point holder', point_holder, temp)
        #point_holder = np.swapaxes(point_holder, 1, 2)
        #print(result[-1], point_holder[-1])
        #result += point_holder.tolist()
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
if main1:
    #ruta = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\40_60 laser 5.2 mW.avi"
    rutaBase = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas"
    ruta1 = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\mov_browneano_agua_45um"
    ruta2="_0.avi"
    files=['0','E','C']#,'B']
    dens=['0%','10%','30%']#,'40%']
    minlen=100
    r2Tarr={}
    times={}
    os.chdir(ruta1)
    files_brown=os.listdir()
    LIMITFRAMES=800000
    plt.figure(figsize=(10,6))

    neff_dict={}
    r2_muestra={}
    time_muestra={}
    for muestra in muestras_list:
        neff_dict[muestra]=0
        r2_muestra[muestra]=[]
        time_muestra[muestra]=[]

    for file in files_brown:

            toler=5
            dia=file[1]
            muestra=file[10]
            muestra_caso=str(int(file[12])+1)

            lista = track_points(file, quality_level=0.10, max_points=10, screen_region=None, tolerance=toler, show=False)
            color=colors[muestras_list.index(muestra)]
            print(file, muestra, color)
            puntos=[]
            len_min=500
            len_max=0
            for elem in range(len(lista)):
                if len(lista[elem][0])>=minlen and np.sqrt(abs(lista[elem][0][-1]-lista[elem][0][0])**2+abs(lista[elem][1][-1]-lista[elem][1][0])**2)<90 and np.sqrt(abs(lista[elem][0][-1]-lista[elem][0][0])**2+abs(lista[elem][1][-1]-lista[elem][1][0])**2)>3:
                    puntos+=[elem]
                    if len(lista[elem][0])<len_min:
                        len_min=len(lista[elem][0])
                    if len(lista[elem][0])>0:
                        len_max=len(lista[elem][0])
                    print('loadok:',elem, '/', len(lista)-1)
            #print(puntos)
            #lista2temp=show_points(file, puntos, quality_level=0.10, max_points=10, screen_region=None, tolerance=toler)

            '''
            r2Ttem=0
            puntosus=0
            for ind in range(len_min):
                if ind>0:
                    for ind2 in puntos:
                        r2tem=0
                        if ind<len(lista[ind2][0]):
                            for ind3 in range(ind):
                                r2tem+=(((lista[ind2][0][ind3]-lista[ind2][0][0])*converpxtom)**2)+(((lista[ind2][1][ind3]-lista[ind2][1][0])*converpxtom)**2)
                            r2tem/=ind
                            r2Ttem+=r2tem
                            puntosus+=1
                    r2Ttem/=puntosus
                    r2_pru.append(r2Ttem)
                    time_pru.append(ind*1/15)
                else:
                    r2_pru.append(0)
                    time_pru.append(0)
            
            r2_muestra[muestra].append(r2_pru)
            time_muestra[muestra].append(time_pru)
            plt.plot(time_pru,r2_pru,'o%s'%color,ms=2)
            '''
            for elem in range(len(lista)):
                r2_pru=[]
                time_pru=[]
                r2Ttem=0
                puntosus=0
                for ind in range(min([len(lista[elem][0]),LIMITFRAMES])):
                    if ind>0:
                        r2tem=0
                        for ind3 in range(ind):
                            r2tem+=(((lista[elem][0][ind3]-lista[elem][0][0])*converpxtom)**2)+(((lista[elem][1][ind3]-lista[elem][1][0])*converpxtom)**2)
                        r2tem/=ind
                        
                        r2_pru.append(r2tem)
                        time_pru.append(ind*1/15)
                    else:
                        r2_pru.append(0)
                        time_pru.append(0)
            
                r2_muestra[muestra].append(r2_pru)
                time_muestra[muestra].append(time_pru)
                plt.plot(time_pru,r2_pru,'-o%s'%color,ms=2)
    muestras_used=list(r2_muestra.keys())
    times_prom={}
    r2_prom={}
    minlen0=100
    skiped=0
    for muestra in muestras_used:
        minlen=1000
        for elem in range(len(r2_muestra[muestra])):
            if len(r2_muestra[muestra][elem])>minlen0:
                if len(r2_muestra[muestra][elem])<minlen:
                    minlen=len(r2_muestra[muestra][elem])

        arrr2=np.full(minlen,0.)
        arrtime=np.full(minlen,0.)

        for elem in range(len(r2_muestra[muestra])):
            if len(r2_muestra[muestra][elem])>minlen0:
                #if len(r2_muestra[muestra][elem])<minlen:
                #    skiped+=1
                #else:
                arrr2+=np.array(r2_muestra[muestra][elem][:minlen])
                arrtime+=np.array(time_muestra[muestra][elem][:minlen])

        arrr2/=len(r2_muestra[muestra])#(max([1,len(r2_muestra[muestra])-skiped]))
        arrtime/=len(r2_muestra[muestra])#(max([1,len(r2_muestra[muestra])-skiped]))
        #if len(r2_muestra[muestra])-skiped==0:
        #    print('0?')
        r2_prom[muestra]=list(arrr2)
        times_prom[muestra]=list(arrtime)
    h0=0
    for key in r2_prom.keys():
            color=colors[muestras_list.index(key)]
            plt.plot(times_prom[key],r2_prom[key],'-o%s'%color,ms=2+len(list(r2_prom.keys()))-h0,label='dens '+dens_str[key]+' (prom)')
            h0+=1
    plt.xlabel('Tiempo (s)')
    plt.ylabel('R^2')
    plt.grid('R^2')
    plt.legend()

    os.chdir(rutaBase)

    #plt.savefig('completo_mov_browneano.png')
    #plt.show()
    plt.close('all')


    T=286.15
    Kb=1.380649E-23
    R=4.4E-6
    a=0.2122065907
    A=T*Kb*a/R
    popt={}
    perr={}
    plt.figure(figsize=(10,6))
    keysl=list(times_prom.keys())
    for key in keysl:
        color=colors[keysl.index(key)]
        x,y=times_prom[key],r2_prom[key]
        popt[key], pcov=curve_fit(lineal, x,y)#, p0=[0,0],bounds=[(-np.inf,np.inf), (0,0.1)])
        perr[key]=np.sqrt(np.diag(pcov))
        xteo=np.linspace(x[0],x[-1],200)
        yteo=lineal(xteo, popt[key][0], popt[key][1])
        print('muestra '+key+' '+dens_str[key]+':  pendiente= (',popt[key][0],'+-',perr[key][0])#,') ; offset= (',popt[key][1],'+-',perr[key][1],')')
        print('n_effectivo = (',A/popt[key][0],'+-', (A/(popt[key][0]**2))*perr[key][0],') \n \n')
        
        neff_dict[key]=[A/popt[key][0],(A/(popt[key][0]**2))*perr[key][0]]

        plt.plot(x,y,'o%s'%color,ms=2,label=key+' '+dens_str[key])
        plt.plot(xteo,yteo,'-%s'%color)
    plt.xlabel('Tiempo (s)')
    plt.ylabel('R^2')
    plt.grid('R^2')
    plt.legend()
    #plt.savefig('completo_mov_browneano_ajuste.png')
    #plt.show()
    plt.close('all')

    fi=open('result_tracker_completo_neff.txt','w')
    fi.write('muestra, neff, errneff. -  converpxtom=%.15f \n'%(converpxtom))
    keys_neff=list(neff_dict.keys())
    for i in range(len(keys_neff)):
        fi.write('%i,%.8f,%.8f\n'%(dens[keys_neff[i]], neff_dict[keys_neff[i]][0],neff_dict[keys_neff[i]][1]))
    fi.close()
else:

    muestra,neff, errneff=np.loadtxt('result_tracker_completo_neff.txt', skiprows=1, delimiter=',',unpack=True)
    neff_dict={}
    dens_1={}
    for key in dens.keys():
        dens_1[dens[key]]=key
    for i, muest in enumerate(muestra):
        neff_dict[dens_1[muest]]=[neff[i], errneff[i]]


print('neff:', neff_dict)





ruta1 = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\arrastre_agua_45um2\\"

os.chdir(ruta1)

if main2:
    #ruta = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\40_60 laser 5.2 mW.avi"
    files=os.listdir()
    print('empieza arrastre...',files)
    mincant=100


    Rad=4.5e-6


    converpxtom=0.000000094339622

    vels_max=[]
    errvmax=0.0027e-5


    Fuerzas={}
    Fuerzas2={}
    Fuerzas_tot={}
    h1=0
    for file in files:
        h1+=1
        if h1 in [1,0]:
            toler=10
        else:
            toler=5
        NotFinish=True
        while NotFinish:
            if file.find('mW')>-1 or file.find('.png')>-1 or file.find('.txt')>-1:
                NotFinish=False
            else:
                print('file',file)
                plt.figure(figsize=(10,6))

                muestra=file[10]
                muestra_caso=file[-5]


                filetempname='poss_selected_vid'+muestra_caso+'_muestra'+muestra+'.txt'
                print('\n\n ','start file...',filetempname)
                readed=False
                

                lista0,select,USEDBALL0 = track_selected_points(file, quality_level=0.10, max_points=10, screen_region=None, tolerance=toler, show=True)
                
                print('readed NOT', USEDBALL0, len(lista0))
                
                lista=[]
                USEDBALL=0
                allok=True
                mal=0
                for b in USEDBALL0:
                    lista.append(lista0[b])
                    USEDBALL+=1
                    if len(lista0[b])<50:
                        mal+=1

                #if mal>len(USEDBALL0)/2:
                #    toler+=5
                #    print('exception rotos mas de la mitad, toler+=5, ',toler, ' - file', file)
                #    continue


                H0=0    
                for b in select:
                    if b not in USEDBALL0:
                        try:
                            H0+=1
                            lista.append(lista0[b])
                        except:
                            H0+=1
                            print('error b not in lista0?', H0, '/', len(select)-USEDBALL)


                color=colors[muestras_list.index(muestra)]
                h0=0
                l0=1
                time_ppal=[]
                v_ppal=[]
                l1=0
                for elem in range(len(lista)):
                    if elem<USEDBALL:
                        if len(lista[elem][0])>l1:
                            l1=len(lista[elem][0])
                v_ppal=np.zeros(l1)
                Cppal=0
                l2=0
                for elem in range(len(lista)):
                    if elem>USEDBALL:
                        if len(lista[elem][0])>l2:
                            l2=len(lista[elem][0])
                vprom=np.zeros(l2)
                Cprom=0

                for elem in range(len(lista)):
                    if len(lista[elem][0])>l0:
                        h0=elem
                        l0=len(lista[elem][0])

                #vprom=np.zeros(len(lista[h0][0]))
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
                        if len(vx)>=len(vprom):
                            vprom+=np.array(vx[:len(vprom)])
                            Cprom+=1
                        #else:
                            #vprom+=vx+list(np.zeros(len(lista[h0][0])-len(vx)))

                        #plt.plot(time1,vx,'-o',ms=1,color=(np.random.random(),np.random.random(),np.random.random()))#,label=str(ind2)+'(%s)'%file)

                    else:
                        #print('used len comp',len(vx),len(v_ppal), v_ppal)
                        if len(vx)>=len(v_ppal):
                            v_ppal+=np.array(vx[:len(v_ppal)])
                            Cppal+=1
                        #else:
                        #    v_ppal+=vx+list(np.zeros(len(v_ppal)-len(vx)))
                        #else:
                        #    plt.plot(time1,vx,'-o',ms=1,color=(np.random.random(),np.random.random(),np.random.random()))#,label=str(ind2)+'(%s)'%file)
                vprom/=Cprom#len(lista)-USEDBALL
                v_ppal/=Cppal#len(lista)-USEDBALL
                
                tprom=np.linspace(0,(len(vprom)-1)*(1/15),len(vprom))
                time_ppal=np.linspace(0,(len(v_ppal)-1)*(1/15),len(v_ppal))

                #a_obj=[]
                #for i in range(len(v_ppal)):
                #    if i==0:
                #        a_obj.append(0)
                #    else:
                #        a_obj.append((v_ppal[i]-v_ppal[i-1])/(1/15))

                #try:

                maxind0, ymax0=list(v_ppal).index(max(v_ppal[:int(len(v_ppal)/3)])),max(v_ppal[:int(len(v_ppal)/3)])

                maxind1, xmax1, ymax1=list(v_ppal).index(max(v_ppal)),time_ppal[list(v_ppal).index(max(v_ppal))],(vprom[list(v_ppal).index(max(v_ppal))]+ymax0)/2
                maxind, xmax, ymax, rest=list(v_ppal).index(max(v_ppal)),time_ppal[list(v_ppal).index(max(v_ppal))],(vprom[list(v_ppal).index(max(v_ppal))]+vprom[list(v_ppal).index(max(v_ppal))+1]+vprom[list(v_ppal).index(max(v_ppal))-1])/3,0
                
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

                if muestra in Fuerzas2.keys():
                    Fuerzas2[muestra][0]+=6*np.pi*Rad*neff_dict[muestra][0]*ymax1
                    Fuerzas2[muestra][1]+=1
                else:
                    Fuerzas2[muestra]=[6*np.pi*Rad*neff_dict[muestra][0]*ymax1,1]

                #vmax=sum(vels_max)/len(vels_max)


                plt.plot(tprom,vprom,'-b',linewidth=3,label='promedio (%s)'%file)
                plt.plot(time_ppal,v_ppal,'-om',ms=3, label='Objetivo Pinza')#,label=str(ind2)+'(%s)'%file)
                plt.plot(xmax,ymax,'or',ms=4,label='Punto calculo F')
                plt.plot(xmax1,ymax1,'*r',ms=4,label='Punto calculo F2')
                plt.title(title,fontsize=12)
                plt.xlabel('Tiempo (s)')
                plt.ylabel('Velocidad (m/s)')
                plt.grid()
                plt.legend()
                plt.savefig('arrastre_%s_compar_file_%s.png'%(muestra,muestra_caso))
                plt.show()
                NotFinish=False

                #except:

                    #plt.close('all')
                    #print('archivo sin resultado por error',filetempname)

                    #toler+=5
                    #print('toler+=5, ',toler, ' - file', file)
                    #continue

else:
    xf1, yf1 = np.loadtxt('result_fuerzas_ppal.txt', delimiter=',', unpack=True)
    xf2, yf2 = np.loadtxt('result_fuerzas2_ppal.txt', delimiter=',', unpack=True)


if main2:
    plt.figure(figsize=(10,6))
    Ftotal=0
    cF=0
    f1=open('result_fuerzas_ppal.txt','w')
    for muestra in Fuerzas.keys():
        f1.write('%i,%.15f\n'%(dens[muestra], Fuerzas[muestra][0]/Fuerzas[muestra][1]))
        plt.plot(dens[muestra], Fuerzas[muestra][0]/Fuerzas[muestra][1]*1e12,'o', color=colors[muestras_list.index(muestra)], label='metodo 1, caso %s'%muestra)
        Ftotal+=Fuerzas[muestra][0]/Fuerzas[muestra][1]
        cF+=1
    f1.close()

    f2=open('result_fuerzas2_ppal.txt','w')
    for muestra in Fuerzas2.keys():
        plt.plot(dens[muestra], Fuerzas2[muestra][0]/Fuerzas2[muestra][1]*1e12,'*', color=colors[muestras_list.index(muestra)], label='metodo 2, caso %s'%muestra)
        f2.write('%i,%.15f\n'%(dens[muestra], Fuerzas2[muestra][0]/Fuerzas2[muestra][1]))
        Ftotal+=Fuerzas2[muestra][0]/Fuerzas2[muestra][1]
        cF+=1
    f2.close()
    desvE=0
    for muestra in Fuerzas.keys():
        desvE+=((Fuerzas[muestra][0]/Fuerzas[muestra][1])-Ftotal)**2

    for muestra in Fuerzas2.keys():
        desvE+=((Fuerzas2[muestra][0]/Fuerzas2[muestra][1])-Ftotal)**2

    desvE=np.sqrt(desvE/cF)

    title='Fuerza total promedio = ('+str(Ftotal*1e12)+' $\pm$ '+str(desvE*1e12)+') [pN]'

    plt.title(title,fontsize=12)
    plt.xlabel('Densidad gl (\% vol/vol)')
    plt.ylabel('Fuerza (pN)')
    plt.grid()
    plt.legend()
    plt.savefig('result_total_fuerzas.png')
    plt.show()

else:
    plt.figure(figsize=(10,6))
    plt.plot(xf1, yf1*1e12,'ob', label='metodo 1')
    plt.plot(xf2, yf2*1e12,'*b', label='metodo 2')
    Ftotal=0
    cF=0
    for i in range(len(xf1)):
        Ftotal+=yf1[i]
        cF+=1
    for i in range(len(xf2)):
        Ftotal+=yf2[i]
        cF+=1
    Ftotal/=cF

    desvE=0
    for i in range(len(xf1)):
        desvE+=(yf1[i]-Ftotal)**2
    for i in range(len(xf2)):
        desvE+=(yf2[i]-Ftotal)**2

    desvE=np.sqrt(desvE/cF)

    title='Fuerza total promedio = ('+str(Ftotal*1e12)+' $\pm$ '+str(desvE*1e12)+') [pN]'
    plt.hlines(Ftotal*1e12, min([min(xf1),min(xf2)]), max([max(xf1),max(xf2)]), linestyle='dashdot',color='b', label='F promedio')
    plt.title(title,fontsize=12)
    plt.xlabel('Densidad gl (%)')
    plt.ylabel('Fuerza (pN)')
    plt.grid()
    plt.legend()
    plt.savefig('result_total_fuerzas.png')
    plt.show()


