import cv2
import numpy as np
import time
import os
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

try:
    import winsound
    def beep():
        winsound.Beep(880, 120)
except ImportError:
    def beep():
        pass

MODEL_PATH = os.path.join(os.path.expanduser("~"), "Desktop", "pose_landmarker_full.task")

IDX = {"LS":11,"RS":12,"LE":13,"RE":14,"LW":15,"RW":16}

CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28)
]

def angle(a, b, c):
    a,b,c = np.array(a),np.array(b),np.array(c)
    cos = np.dot(a-b,c-b)/(np.linalg.norm(a-b)*np.linalg.norm(c-b)+1e-6)
    return float(np.degrees(np.arccos(np.clip(cos,-1,1))))

def semi_rect(img,x,y,w,h,r,color,alpha=0.65):
    ov=img.copy()
    cv2.rectangle(ov,(x+r,y),(x+w-r,y+h),color,-1)
    cv2.rectangle(ov,(x,y+r),(x+w,y+h-r),color,-1)
    for cx,cy in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
        cv2.circle(ov,(cx,cy),r,color,-1)
    cv2.addWeighted(ov,alpha,img,1-alpha,0,img)

def draw_pose(frame,lms,H,W):
    pts={}
    for i,lm in enumerate(lms):
        pts[i]=(int(lm.x*W),int(lm.y*H))
        cv2.circle(frame,pts[i],4,(220,200,60),-1)
    for a_i,b_i in CONNECTIONS:
        if a_i in pts and b_i in pts:
            cv2.line(frame,pts[a_i],pts[b_i],(180,180,180),2)

def main():
    if not os.path.exists(MODEL_PATH):
        print("Model bulunamadi:", MODEL_PATH)
        return

    opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.55,
        min_pose_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    detector = mp_vision.PoseLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Kamera acilamadi!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)

    counter=0; state="UP"; avg_ang=0.0
    DOWN_THR=90; UP_THR=160
    fps=0.0; prev_t=time.time(); flash=0

    GREEN=(80,220,100); RED=(60,80,240); WHITE=(240,240,240)
    DARK=(15,15,20); ORANGE=(40,160,255); FLASH=(60,220,120)

    print("Baslatildi! Q/ESC=cikis, R=sifirla")

    while cap.isOpened():
        ret,frame=cap.read()
        if not ret:
            continue
        frame=cv2.flip(frame,1)
        H,W=frame.shape[:2]
        now=time.time()
        fps=0.9*fps+0.1/(now-prev_t+1e-6)
        prev_t=now

        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        mp_img=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
        res=detector.detect_for_video(mp_img,int(now*1000))
        detected=bool(res.pose_landmarks)

        if detected:
            lm=res.pose_landmarks[0]
            gp=lambda k:[lm[IDX[k]].x,lm[IDX[k]].y]
            a_l=angle(gp("LS"),gp("LE"),gp("LW"))
            a_r=angle(gp("RS"),gp("RE"),gp("RW"))
            vl=lm[IDX["LE"]].visibility or 0
            vr=lm[IDX["RE"]].visibility or 0
            raw=(a_l+a_r)/2 if (vl>0.5 and vr>0.5) else (a_l if vl>=vr else a_r)
            avg_ang=0.7*avg_ang+0.3*raw
            if avg_ang<DOWN_THR and state=="UP":
                state="DOWN"
            if avg_ang>UP_THR and state=="DOWN":
                state="UP"; counter+=1; flash=12; beep()
                print(f"  Sinav #{counter} ({avg_ang:.1f})")
            draw_pose(frame,lm,H,W)

        if flash>0:
            ov=frame.copy()
            cv2.rectangle(ov,(0,0),(W,H),FLASH,-1)
            cv2.addWeighted(ov,flash/12*0.25,frame,1-flash/12*0.25,0,frame)
            flash-=1

        semi_rect(frame,10,10,280,110,12,DARK)
        cv2.putText(frame,str(counter),(30,80),cv2.FONT_HERSHEY_SIMPLEX,2.8,GREEN,5,cv2.LINE_AA)
        cv2.putText(frame,"PUSH-UPS",(140,55),cv2.FONT_HERSHEY_SIMPLEX,0.55,WHITE,1,cv2.LINE_AA)
        sc=GREEN if state=="UP" else RED
        semi_rect(frame,10,130,140,48,10,sc,0.85)
        cv2.putText(frame,state,(28,163),cv2.FONT_HERSHEY_SIMPLEX,1.1,WHITE,3,cv2.LINE_AA)

        if detected:
            ctr=(80,H-80)
            cv2.putText(frame,f"{int(avg_ang)}",(ctr[0]-18,ctr[1]+8),cv2.FONT_HERSHEY_SIMPLEX,0.65,WHITE,2,cv2.LINE_AA)
            cv2.putText(frame,"ELBOW",(ctr[0]-28,H-18),cv2.FONT_HERSHEY_SIMPLEX,0.42,(160,160,160),1,cv2.LINE_AA)

        cv2.putText(frame,f"FPS {fps:.0f}",(W-100,36),cv2.FONT_HERSHEY_SIMPLEX,0.6,(120,120,130),1,cv2.LINE_AA)

        if not detected:
            semi_rect(frame,W//2-200,H//2-30,400,60,10,(20,20,100),0.8)
            cv2.putText(frame,"Kisi tespit edilemedi",(W//2-170,H//2+12),cv2.FONT_HERSHEY_SIMPLEX,0.9,(100,140,255),2,cv2.LINE_AA)

        cv2.putText(frame,"Q/ESC: Cikis   R: Sifirla",(10,H-12),cv2.FONT_HERSHEY_SIMPLEX,0.42,(90,90,100),1,cv2.LINE_AA)
        cv2.imshow("Push-Up Counter",frame)

        key=cv2.waitKey(1)&0xFF
        if key in (ord('q'),27):
            break
        elif key==ord('r'):
            counter=0; state="UP"; avg_ang=0.0
            print("  Sifirlandi.")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print(f"\nBitti! Toplam: {counter} sinav.")

if __name__=="__main__":
    main()