import base64
import cv2
import streamlit as st

def show_interactive_viewer(image, scale, pan_enabled, height=320):
    # 영상 PNG 인코딩
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("이미지 인코딩 실패")

    # HTML에서 사용할 영상 데이터 생성
    image_base64 = base64.b64encode(encoded.tobytes()).decode("utf-8")
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
        *{{ box-sizing: border-box; }}
        body {{ margin: 0;
                overflow: hidden; }}
        #viewport {{
            position: relative;
            width: 100%;
            height: 100vh;
            background: black;
            overflow: hidden;
            border-radius: 8px;
            touch-action:none;
            cursor: {"grab" if pan_enabled else "default"}; 
        }}
        #medical-image {{
            position: absolute;
            top : 50%;
            left: 50%;
            width: 100%;
            height: 100%;
            object-fit: contain;
            transform-origin: center;
            pointer-events: none;
            user-select: none;
            }}
        </style>
    </head>
    <body>
        <div id="viewport">
            <img id="medical-image" 
            src="data:image/png;base64,{image_base64}" 
            draggable="false">
        </div>
        <script>
            const viewport = document.getElementById("viewport");
            const image = document.getElementById("medical-image"); 
            const scale = {float(scale)};
            const panEnabled = {str(pan_enabled).lower()};

            let offsetX = 0;
            let offsetY = 0;

            let startX = 0;
            let startY = 0;

            let dragging = false;

            // 영상 확대 및 이동 적용
            function updateTransform() {{
                image.style.transform = 
                `translate(-50%, -50%) translate(${{offsetX}}px, ${{offsetY}}px) 
                scale(${{scale}})`;
            }}
            updateTransform();

            // 마우스 누르기
            viewport.addEventListener("pointerdown", (event) => {{
                if(!panEnabled || event.button !== 0) return;
                dragging = true;
                startX = event.clientX - offsetX;
                startY = event.clientY - offsetY;
                viewport.setPointerCapture(event.pointerId);
                viewport.style.cursor = "grabbing";
            }});

            // 마우스 움직이기
            viewport.addEventListener("pointermove", (event) => {{
                if(!dragging) return;
                const limitX = viewport.clientWidth * scale / 2;
                const limitY = viewport.clientHeight * scale / 2;
                
                offsetX = Math.max(-limitX, Math.min(limitX, event.clientX - startX));
                offsetY = Math.max(-limitY, Math.min(limitY, event.clientY - startY));
                updateTransform();
            }});

            // 마우스 놓기
            function stopDragging() {{
                dragging = false;
                viewport.style.cursor = panEnabled ? "grab" : "default";
                }}
            viewport.addEventListener("pointerup", stopDragging);
            viewport.addEventListener("pointercancel", stopDragging);
            viewport.addEventListener("lostpointercapture", stopDragging);
            
            // 브라우저 기본 이미지 드래그 방지
            viewport.addEventListener("dragstart", (event) => {{
                event.preventDefault();
            }});
        </script>
    </body>
    </html>
    """

    st.iframe(html, height=height)