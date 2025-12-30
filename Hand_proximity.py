import cv2
import numpy as np
import time


FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAM_INDEX = 0

#Virtual object: rectangle in normalozed coords(x1,y1,x2,y2)relative to frame size
VOBJ = (0.35,0.25,0.65,0.75) #center tall rectangle

# Distance thresholds in pixels (will be scaled depending on frame size)
# These are distances from fingertip to the rectangle boundary.
SAFE_DIST = 140 #comfortably far
WARN_DIST = 60 #approaching
# Danger = inside rectangle or dist <= 0 or <= some small threshold

#morphology kernal size for mask cleanup
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))



def draw_state_overlay(frame,state,fps):
    h,w = frame.shape[:2]
    #draw state text
    if state == 'SAFE':
        color = (0,200,0)
    elif state == 'WARNING':
        color = (0,180,255)
    else:
        color = (0,0,255)

    cv2.putText(frame,f'STATE:{state}',(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.9,color,2,cv2.LINE_AA)
    cv2.putText(frame,f'FPS:{fps:.1f}',(10,60),cv2.FONT_HERSHEY_SIMPLEX,0.7,(200,200,200),1,cv2.LINE_AA)

    #Danger bnner

    if state == 'DANGER':
        text = 'DANGER DANGER'
        # large centered red text with black outline
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 2.0, 5)
        x = (w - tw)//2
        y = int(h*0.12)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 2.0, (0,0,255), 5, cv2.LINE_AA)

#contour centroid finding:
def contour_centroid(cnt):
    m = cv2.moments(cnt)
    if m['m00'] == 0:
        return None
    cx = int(m['m10']/m['m00'])
    cy = int(m['m01']/m['m00'])
    return (cx,cy)



def point_rect_distance(pt,rect):
    #rect given as (x1,y1,x2,y2) in pixel coords
    x,y = pt
    x1,y1,x2,y2 = rect
     # if inside rect -> negative or zero distance
    if x1<=x <=x2 and y1<=y <=y2:
        return -min(x-x1,x2-x,y-y1,y2-2)#negative depth
    #else distance to nearest edge(positive)
    dx = max(x1-x,0,x-x2)
    dy = max(y1-y,0,y-y2)
    return int(np.hypot(dx,dy)) #hypot=(underroot(dx2+dy2))

##1Video capture

# 1. Create a video capture object (0 is usually the default webcam)

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print('Cannot open camera')
        return

  # Default HSV skin range (broad).
    lower = np.array([0,30,60])
    upper = np.array([20,150,255])
    debug_draw = True
    prev = time.time()
    fps = 0.0

    #precompute pixel rect
    rect_px = None

    while True:
        t0 = time.time()
        #capture frame-by-frame
        ret, frame = cap.read()

        if not ret:
            print("Error: Could not read frame")
            break
    
        frame = cv2.flip(frame,1)
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        h,w = frame.shape[:2]

        #define virtual object rectangle in pixels
        x1 = int(VOBJ[0]*w)
        y1 = int(VOBJ[1]*h)
        x2 = int(VOBJ[2]*w)
        y2 = int(VOBJ[3]*h)
        rect_px = (x1,y1,x2,y2)

        #Skin detection
        hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,lower,upper)

        #morphological cleanup
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,KERNEL,iterations=1)
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,KERNEL,iterations=2)
        mask = cv2.GaussianBlur(mask,(7,7),0)
    
        #find counters
        contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    
        fingertip = None
        centroid = None
        largest_area = 0

        if contours:
            #choose largest contour as hand
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > largest_area:
                    largest_cnt = cnt
                    largest_area = area

            if largest_area > 3000: #min area threshold to ignore noise
                cnt = largest_cnt
                centroid = contour_centroid(cnt)

                #find farthest point on contour from centroid ->fingertip candidate
                if centroid is not None:
                    cx,cy = centroid
                    pts = cnt.reshape(-1,2)
                    dists = []
                    for x,y in pts:
                        d = np.sqrt((x-cx)**2 +(y-cy)**2)
                        dists.append(d)
                    dists = np.array(dists)
                    idx = np.argmax(dists) #finds the index of the single largest distance
                    fingertip = tuple(pts[idx].tolist())

                    #draw fingertip->rect nearest line for clarity
                    if debug_draw:
                        cv2.drawContours(frame,[cnt],-1,(100,255,100),2)
                        cv2.circle(frame,centroid,5,(255,0,0),-1)
                        cv2.circle(frame,fingertip,8,(0,0,255),-1)

        #compute state relative to virtual object 
        state = 'SAFE'
        if fingertip is not None:
            dist = point_rect_distance(fingertip,rect_px)
            #print(dist)
            if dist <=0:
                state = 'DANGER'
            elif dist <= WARN_DIST:
                state = 'DANGER' if dist <= 0 else ('WARNING' if dist <= WARN_DIST else 'SAFE')
            elif dist <= SAFE_DIST:
                state = 'WARNING'
            else:
                state = 'SAFE'

            #draw fingertip
            if debug_draw:
                fx,fy = fingertip
                #clamp nearest point on rect
                nx = min(max(fx,x1),x2)
                ny = min(max(fy,y1),y2)
                cv2.line(frame,(fx,fy),(nx,ny),(200,200,0),2)
                cv2.putText(frame, f'dist:{dist}', (fx+10, fy+10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,0), 1)
            else:
               state = 'SAFE'
    
            
                    # draw virtual rectangle with color depending on state
        if state == 'SAFE':
            rcol = (0, 200, 0)
        elif state == 'WARNING':
            rcol = (0, 180, 255)
        else:
            rcol = (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), rcol, 3)

        # compute FPS
        t1 = time.time()
        dt = t1 - prev
        prev = t1
        if dt > 0:
            fps = 0.9*fps + 0.1*(1.0/dt)

        draw_state_overlay(frame, state, fps)

        # show mask in a small window for debugging
        if debug_draw:
            mask_small = cv2.resize(mask, (200, 150))
            # put mask at top-right
            frame[0:150, w-200:w] = cv2.cvtColor(mask_small, cv2.COLOR_GRAY2BGR)

        cv2.imshow('Hand Proximity POC', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('a'):
            debug_draw = not debug_draw
        elif key == ord('s'):
            # sample center patch for auto-calibration
            sx1 = w//2 - 40
            sy1 = h//2 - 40
            sx2 = w//2 + 40
            sy2 = h//2 + 40
            sample = hsv[sy1:sy2, sx1:sx2]
            # compute mean and std
            mean = np.mean(sample.reshape(-1, 3), axis=0)
            std = np.std(sample.reshape(-1, 3), axis=0)
            # set lower/upper with margins
            low = mean - 2.0*std
            high = mean + 2.0*std
            # clamp
            low = np.maximum(low, [0, 10, 10])
            high = np.minimum(high, [179, 255, 255])
            lower = low.astype(np.uint8)
            upper = high.astype(np.uint8)
            print('Calibrated HSV lower,upper ->', lower, upper)

        # small delay to keep CPU usable


    #release resources and close windows
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()







