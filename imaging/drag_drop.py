import base64
import cv2 
import streamlit as st

# 썸네일을 웹에서 표시할 수 있는 형식으로 변환
def encode_thumbnail(image):
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise ValueError("썸네일 변환 실패")
    encoded = base64.b64encode(buffer.tobytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

thumbnail_component = st.components.v2.component(
    "pacs_draggable_thumbnails",
    html="""<div class="thumbnail-list">
    </div>""",
    css="""
    .thumbnail-list{
        display: flex;
        gap:10px;
        overflow-x: auto;
        padding: 8px 2px; }
        .thumbnail-item{
        flex:0 0 100px;
        text-align: center;
        cursor: grab;
        font-size: 12px; }
    .thumbnail-item img {
        width: 100%;
        border-radius: 5px;
        background: black; }
    .thumbnail-item:active{
        cursor: grabbing; }
    .thumbnail-item.selected {
        outline: 2px solid #4A90E2;
        outline-offset: -2px;
        border-radius: 6px;
        background: rgba(74, 144, 226, 0.1); }
    """,
    js = """
    export default function(component){
    const {parentElement, data,setTriggerValue} = component;
    const list = parentElement.querySelector(".thumbnail-list");
    list.replaceChildren(); 
     for (const item of data.items) {
        const card = document.createElement("div");
        card.className = "thumbnail-item";
        if (!data.draggable && item.payload.series_index === data.selected_index){
            card.classList.add("selected"); }
        card.draggable = data.draggable;
        card.style.cursor = data.draggable ? "grab" : "pointer";

        const image = document.createElement("img");
        image.src = item.image;
        image.draggable = false;
        const label = document.createElement("div");
        label.textContent = item.label;
        card.append(image, label);
        card.addEventListener("dragstart", (event) => {
            if (!data.draggable){
                event.preventDefault();
                return; }
            event.dataTransfer.setData(
                "application/x-pacs",
                JSON.stringify(item.payload));
                event.dataTransfer.effectAllowed = "copy";});

        card.addEventListener("click", () => {
        if (!data.draggable){
            list.querySelectorAll(".thumbnail-item").forEach(
                element => element.classList.remove("selected"));
            card.classList.add("selected");
            setTriggerValue("selected", item.payload); } 
        });
        list.appendChild(card);} }""", )
drop_component=st.components.v2.component(
    "pacs_drop_target",
    html="""<div class = "drop-zone"> 
        영상을 여기에 끌어다 놓으세요 </div>""",
    css="""
    .drop-zone{
        border:2px dashed #808080;
        border-radius: 6px;
        min-height: 350px;
        display: flex;
        align-items: center;
        justify-content: center;
        box-sizing: border-box;
        text-align: center;
        font-size: 13px;
        color: #808080;
        background: rgba(128, 128, 128, 0.03); }
    .drop-zone.drag-over{
        border-color: #4A90E2;
        background: rgba(74, 144, 226, 0.15); }""",
    js="""
    export default function(component){
        const{ parentElement, setTriggerValue} = component;
        const zone = parentElement.querySelector(".drop-zone");
        zone.ondragover = (event) => {
            event.preventDefault();
            event.dataTransfer.dropEffect="copy";
            zone.classList.add("drag-over"); };
        zone.ondragleave = () => {
            zone.classList.remove("drag-over"); };
        zone.ondrop = (event) =>{
            event.preventDefault();
            zone.classList.remove("drag-over");
            const raw = event.dataTransfer.getData("application/x-pacs");
            if (!raw) return; 
            try {
                const payload = JSON.parse(raw);
                setTriggerValue("dropped", payload);
            } catch(error) { console.error(error); } 
        }; 
}""",)

# 드래그 가능한 썸네일 목록 표시
def show_draggable_thumbnails(items, key, draggable=True , selected_index = None):
    return thumbnail_component( data={"items" : items, "draggable": draggable, "selected_index": selected_index, },
                               key=key, on_selected_change=lambda:None, )
# 영상 드롭 영역 표시
def show_drop_target(viewer_key):
    return drop_component(
        key=f"drop_target_{viewer_key}", on_dropped_change = lambda:None, )