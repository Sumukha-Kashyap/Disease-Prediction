const API = window.APP_CONFIG.API_BASE_URL;
const predictionButtons = document.querySelectorAll(".predict-btn");
const quickButtons = document.querySelectorAll(".quick-btn");
const historyTable = document.querySelector(".history-table tbody");
const assistantMessage = document.querySelector(".assistant-message p");
let currentModule = "";
const fileInput = document.createElement("input");
fileInput.type = "file";
fileInput.hidden = true;
document.body.appendChild(fileInput);
function showMessage(message){
    assistantMessage.innerHTML = message;
}
function addHistory(disease,result,confidence){
    const date = new Date().toLocaleDateString();
    const row = document.createElement("tr");
    row.innerHTML=`
        <td>${date}</td>
        <td>${disease}</td>
        <td>${result}</td>
        <td>${confidence}</td>
        <td><span class="success">Completed</span></td>
    `;
    historyTable.prepend(row);
}
function showResult(title,data){
    let confidence=data.confidence || data.probability || "N/A";
    let prediction=
        data.prediction ??
        data.result ??
        data.class ??
        JSON.stringify(data);
    alert(
`${title}
Prediction : ${prediction}
Confidence : ${confidence}`
    );
    addHistory(title,prediction,confidence);
    showMessage(`${title} prediction completed successfully.`);
}
async function uploadFile(endpoint,file){
    const formData=new FormData();
    formData.append("file",file);
    showMessage("Uploading report...");
    try{
        const response=await fetch(API+endpoint,{
            method:"POST",
            body:formData
        });
        const data=await response.json();
        return data;
    }catch(err){
        alert("Backend not connected.");
        console.error(err);
    }
}
async function postJSON(endpoint,payload){
    showMessage("Running AI prediction...");
    try{
        const response=await fetch(API+endpoint,{
            method:"POST",
            headers:{
                "Content-Type":"application/json"
            },
            body:JSON.stringify(payload)
        });
        return await response.json();
    }
    catch(err){
        alert("Backend connection failed.");
        console.log(err);
    }
}
predictionButtons.forEach((btn,index)=>{
    btn.addEventListener("click",()=>{
        if(index===0){
            currentModule="heart";
            startHeartPrediction();
        }
        if(index===1){
            currentModule="pneumonia";
            fileInput.accept=".png,.jpg,.jpeg";
            fileInput.click();
        }
        if(index===2){
            currentModule="kidney";
            startKidneyPrediction();
        }
    });
});
quickButtons.forEach((btn,index)=>{
    btn.addEventListener("click",()=>{
        if(index===0){
            startHeartPrediction();
        }
        if(index===1){
            currentModule="pneumonia";
            fileInput.accept=".png,.jpg,.jpeg";
            fileInput.click();
        }
        if(index===2){

            startKidneyPrediction();
        }
    });
});
fileInput.addEventListener("change",async()=>{
    if(currentModule!=="pneumonia") return;
    const file=fileInput.files[0];
    if(!file) return;
    const result=await uploadFile("/predict/pneumonia",file);
    showResult("Pneumonia",result);
});
// ===============================
// HEART DISEASE PREDICTION
// ===============================
async function predictHeart() {
    window.location.href = "heart.html";
}
// ===============================
// KIDNEY DISEASE PREDICTION
// ===============================

async function predictKidney() {
    window.location.href = "kidney.html";
    };


// ==========================================
// HISTORY (LOCAL STORAGE)
// ==========================================

function saveHistory(disease, prediction, confidence) {
    let history = JSON.parse(localStorage.getItem("medivision_history")) || [];
    history.unshift({
        date: new Date().toLocaleString(),
        disease,
        prediction,
        confidence
    });
    if (history.length > 20) {
        history.pop();
    }
    localStorage.setItem(
        "medivision_history",
        JSON.stringify(history)
    );
}
function loadHistory() {
    let history = JSON.parse(localStorage.getItem("medivision_history")) || [];
    historyTable.innerHTML = "";
    history.forEach(item => {
        const row = document.createElement("tr");
        row.innerHTML = `
            <td>${item.date}</td>
            <td>${item.disease}</td>
            <td>${item.prediction}</td>
            <td>${item.confidence}</td>
            <td><span class="success">Completed</span></td>
        `;
        historyTable.appendChild(row);
    });
}
// ==========================================
// OVERRIDE showResult()
// ==========================================

function showResult(title, data) {

    const confidence =
        data.confidence ??
        data.probability ??
        "N/A";

    const prediction =
        data.prediction ??
        data.result ??
        data.class ??
        JSON.stringify(data);
    saveHistory(title, prediction, confidence);
    loadHistory();
    showMessage(
        `${title} prediction completed successfully.`
    );
    const card = document.createElement("div");
    card.style.position = "fixed";
    card.style.top = "50%";
    card.style.left = "50%";
    card.style.transform = "translate(-50%,-50%)";
    card.style.background = "#ffffff";
    card.style.padding = "30px";
    card.style.borderRadius = "18px";
    card.style.boxShadow = "0 15px 40px rgba(0,0,0,.25)";
    card.style.zIndex = "9999";
    card.style.minWidth = "350px";
    card.style.textAlign = "center";
    card.innerHTML = `
        <h2 style="color:#2563EB;margin-bottom:15px;">
            ${title}
        </h2>
        <h1 style="color:#16A34A;margin-bottom:10px;">
            ${prediction}
        </h1>
        <p style="font-size:18px;">
            Confidence : <b>${confidence}</b>
        </p>
        <br>
        <button id="closePrediction"
        style="
        padding:12px 25px;
        border:none;
        border-radius:10px;
        background:#2563EB;
        color:white;
        cursor:pointer;">
        Close
        </button>
    `;
    document.body.appendChild(card);
    document
        .getElementById("closePrediction")
        .onclick = () => card.remove();
}
// ==========================================
// SIDEBAR ACTIVE MENU
// ==========================================
document.querySelectorAll(".menu li").forEach(item => {
    item.onclick = function () {
        document
            .querySelectorAll(".menu li")
            .forEach(i => i.classList.remove("active"));
        this.classList.add("active");
    };
});
// ==========================================
// QUICK BUTTON ANIMATION
// ==========================================
document
.querySelectorAll(".quick-btn")
.forEach(btn=>{
    btn.addEventListener("mouseenter",()=>{
        btn.style.transform="scale(1.04)";
    });
    btn.addEventListener("mouseleave",()=>{
        btn.style.transform="scale(1)";
    });
});
// ==========================================
// INITIALIZE
// ==========================================
window.onload = () => {
    loadHistory();
    showMessage(
        "Welcome to MediFusion AI. Choose a prediction module to begin."
    );
};
// =============================
// HEART REPORT UPLOAD
// =============================
async function predictHeart() {
    const fileInput = document.getElementById("heartFile");
    if (!fileInput || fileInput.files.length === 0) {
        alert("Please select a medical report.");
        return;
    }
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    document.getElementById("heartResult").innerHTML =
        "<h3>Analyzing report...</h3>";
    try {
        const response = await fetch(API_BASE_URL + "/predict/heart-report", {
            method: "POST",
            body: formData
        });
        const result = await response.json();
        document.getElementById("heartResult").innerHTML = `
            <div class="card">
                <h2>${result.label}</h2>
                <p><b>Risk :</b> ${result.risk}</p>
                <p><b>Confidence :</b> ${result.confidence}%</p>
                <p>${result.interpretation}</p>
            </div>
        `;
    }
    catch (err) {
        console.log(err);
        alert("Prediction failed.");
    }
}
function predictHeart() {
    window.location.href = "heart.html";
}
function predictKidney() {
    window.location.href = "kidney.html";
}
function predictPneumonia() {
    window.location.href = "pneumonia.html";
}
async function uploadXray() {
    const file = document.getElementById("xrayImage").files[0];
    if (!file) {
        alert("Please choose an X-ray image.");
        return;
    }
    const formData = new FormData();
    formData.append("file", file);
    try {
        const response = await fetch(API_BASE + "/predict/pneumonia", {
            method: "POST",
            body: formData
        });
        const data = await response.json();
        document.getElementById("result").innerHTML = `
            <h3>${data.label}</h3>
            <p><b>Confidence:</b> ${data.confidence}</p>
            <p>${data.interpretation}</p>
        `;
    } catch (err) {
        alert("Prediction failed.");
        console.log(err);
    }
}
async function uploadKidneyReport() {
    const file =
        document.getElementById("kidneyReport").files[0];
    if (!file) {
        alert("Please upload a report.");
        return;
    }
    alert(
        "OCR Report Analysis will be integrated.\n\nFor tomorrow's presentation this page is ready."
    );
}