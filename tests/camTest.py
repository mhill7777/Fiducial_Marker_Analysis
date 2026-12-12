import cv2
import time

def test_all_cameras():
    print("[INFO] Scanning camera indices 0 to 3...")
    
    for index in range(4):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"\n-> Found active stream on Index {index}!")
                print(f"   Resolution: {frame.shape[1]}x{frame.shape[0]}")
                print(f"   Displaying feed for 4 seconds. Press 'q' to skip to the next index, or any other key...")
                
                start_time = time.time()
                while time.time() - start_time < 4.0:
                    ret, frame = cap.read()
                    if ret:
                        cv2.imshow(f"Testing Camera Index {index}", frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                cv2.destroyAllWindows()
                cap.release()
            else:
                print(f"-> Index {index} opened, but could not read frames.")
                cap.release()
        else:
            print(f"-> Index {index} is not available.")

    print("\n[INFO] Camera scan complete. Note which index showed your Logitech C920!")

if __name__ == "__main__":
    test_all_cameras()