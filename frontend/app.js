/**
 * =========================================================
 * MEDIVISION AI - CLIENT APPLICATION LOGIC
 * =========================================================
 */

const API_BASE = (window.APP_CONFIG && window.APP_CONFIG.API_BASE_URL) ? window.APP_CONFIG.API_BASE_URL : '';

// ---------------------------------------------------------
// 1. PATIENT PROFILE STATE MANAGEMENT
// ---------------------------------------------------------

const PATIENT_STORAGE_KEY = 'medivision_active_patient';
const HISTORY_STORAGE_KEY = 'medivision_report_history';

function getPatientProfile() {
    try {
        const stored = sessionStorage.getItem(PATIENT_STORAGE_KEY) || localStorage.getItem(PATIENT_STORAGE_KEY);
        if (stored) {
            return JSON.parse(stored);
        }
    } catch (e) {
        console.error('Failed to parse patient profile', e);
    }
    return null;
}

function setPatientProfile(profile) {
    try {
        const json = JSON.stringify(profile);
        sessionStorage.setItem(PATIENT_STORAGE_KEY, json);
        localStorage.setItem(PATIENT_STORAGE_KEY, json);
    } catch (e) {
        console.error('Failed to store patient profile', e);
    }
}

function clearPatientProfile() {
    sessionStorage.removeItem(PATIENT_STORAGE_KEY);
    localStorage.removeItem(PATIENT_STORAGE_KEY);
}

function updatePatientBadges() {
    const patient = getPatientProfile();
    const badges = document.querySelectorAll('.active-patient-chip, .hero-patient-tag');

    badges.forEach(badge => {
        if (patient && patient.name) {
            badge.style.display = 'flex';
            const nameEl = badge.querySelector('.patient-name') || badge.querySelector('.name');
            const detailsEl = badge.querySelector('.patient-meta') || badge.querySelector('.details');
            if (nameEl) nameEl.textContent = patient.name;
            if (detailsEl) {
                const ageText = patient.age ? `${patient.age} yrs` : '';
                const genderText = patient.gender && patient.gender !== 'Prefer not to say' ? patient.gender : '';
                detailsEl.textContent = [ageText, genderText].filter(Boolean).join(' • ') || 'Details on file';
            }
        } else {
            const nameEl = badge.querySelector('.patient-name') || badge.querySelector('.name');
            const detailsEl = badge.querySelector('.patient-meta') || badge.querySelector('.details');
            if (nameEl) nameEl.textContent = 'Guest Patient';
            if (detailsEl) detailsEl.textContent = 'Click to set profile';
        }
    });
}

function editPatientProfile() {
    window.location.href = 'index.html';
}

// ---------------------------------------------------------
// 2. ONBOARDING & FORM VALIDATION
// ---------------------------------------------------------

function initOnboarding() {
    const form = document.getElementById('patientOnboardingForm');
    if (!form) return;

    // Prefill if already set
    const existing = getPatientProfile();
    if (existing) {
        const nameInput = document.getElementById('patientName');
        const ageInput = document.getElementById('patientAge');
        if (nameInput && existing.name) nameInput.value = existing.name;
        if (ageInput && existing.age) ageInput.value = existing.age;

        if (existing.gender) {
            const radio = document.querySelector(`input[name="gender"][value="${existing.gender}"]`);
            if (radio) {
                radio.checked = true;
                const option = radio.closest('.gender-option');
                if (option) option.classList.add('selected');
            }
        }
    }

    // Gender radio styling
    document.querySelectorAll('.gender-option').forEach(option => {
        option.addEventListener('click', () => {
            document.querySelectorAll('.gender-option').forEach(o => o.classList.remove('selected'));
            option.classList.add('selected');
            const radio = option.querySelector('input[type="radio"]');
            if (radio) radio.checked = true;
        });
    });

    form.addEventListener('submit', (e) => {
        e.preventDefault();
        if (validateAndSavePatient()) {
            window.location.href = 'dashboard.html';
        }
    });
}

function validateAndSavePatient() {
    const nameInput = document.getElementById('patientName');
    const ageInput = document.getElementById('patientAge');
    const genderRadio = document.querySelector('input[name="gender"]:checked');

    const nameError = document.getElementById('nameError');
    const ageError = document.getElementById('ageError');
    const genderError = document.getElementById('genderError');

    let isValid = true;

    // Validate Name
    const name = nameInput ? nameInput.value.trim() : '';
    if (!name) {
        if (nameInput) nameInput.classList.add('is-invalid');
        if (nameError) nameError.textContent = 'Please enter your full name.';
        isValid = false;
    } else if (name.length < 2) {
        if (nameInput) nameInput.classList.add('is-invalid');
        if (nameError) nameError.textContent = 'Name should be at least 2 characters long.';
        isValid = false;
    } else {
        if (nameInput) nameInput.classList.remove('is-invalid');
        if (nameError) nameError.textContent = '';
    }

    // Validate Age
    const ageVal = ageInput ? ageInput.value.trim() : '';
    const age = parseInt(ageVal, 10);
    if (!ageVal || isNaN(age)) {
        if (ageInput) ageInput.classList.add('is-invalid');
        if (ageError) ageError.textContent = 'Please enter a valid numerical age.';
        isValid = false;
    } else if (age < 1 || age > 120) {
        if (ageInput) ageInput.classList.add('is-invalid');
        if (ageError) ageError.textContent = 'Please enter a realistic age between 1 and 120.';
        isValid = false;
    } else {
        if (ageInput) ageInput.classList.remove('is-invalid');
        if (ageError) ageError.textContent = '';
    }

    // Validate Gender
    let gender = genderRadio ? genderRadio.value : 'Prefer not to say';

    if (!isValid) return false;

    // Save profile
    const profile = {
        name: name,
        age: age,
        gender: gender,
        updated_at: new Date().toISOString()
    };
    setPatientProfile(profile);
    return true;
}

// ---------------------------------------------------------
// 3. PREFILL DISEASE SCREENING FORMS
// ---------------------------------------------------------

function prefillDiseaseForms() {
    const patient = getPatientProfile();
    if (!patient) return;

    // Heart form prefill
    const heartAge = document.getElementById('heart-age');
    const heartSex = document.getElementById('heart-sex');
    if (heartAge && patient.age) heartAge.value = patient.age;
    if (heartSex && patient.gender) {
        if (patient.gender.toLowerCase() === 'female') heartSex.value = "0";
        else if (patient.gender.toLowerCase() === 'male') heartSex.value = "1";
    }

    // Kidney form prefill
    const kidneyAge = document.getElementById('kidney-Age');
    const kidneyGender = document.getElementById('kidney-Gender');
    if (kidneyAge && patient.age) kidneyAge.value = patient.age;
    if (kidneyGender && patient.gender) {
        if (patient.gender.toLowerCase() === 'female') kidneyGender.value = "0";
        else if (patient.gender.toLowerCase() === 'male') kidneyGender.value = "1";
    }
}

// ---------------------------------------------------------
// 4. SCREENING INFERENCE HANDLERS
// ---------------------------------------------------------

// --- HEART DISEASE (ECG) ---
function initHeartUpload() {
    const fileInput = document.getElementById('heartImage');
    const dropzone = document.getElementById('uploadDropzone');
    const previewCard = document.getElementById('filePreviewCard');
    const previewThumb = document.getElementById('previewThumb');
    const fileNameEl = document.getElementById('previewFileName');
    const fileSizeEl = document.getElementById('previewFileSize');

    if (!fileInput) return;

    if (dropzone) {
        dropzone.addEventListener('click', () => fileInput.click());
        dropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        });
        dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
            if (e.dataTransfer.files.length) {
                fileInput.files = e.dataTransfer.files;
                handleFileSelect(e.dataTransfer.files[0]);
            }
        });
    }

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) {
            handleFileSelect(fileInput.files[0]);
        }
    });

    function handleFileSelect(file) {
        if (!file) return;
        if (fileNameEl) fileNameEl.textContent = file.name;
        if (fileSizeEl) fileSizeEl.textContent = (file.size / (1024 * 1024)).toFixed(2) + ' MB';

        if (file.type.startsWith('image/')) {
            const reader = new FileReader();
            reader.onload = (e) => {
                if (previewThumb) previewThumb.src = e.target.result;
                if (previewCard) previewCard.classList.add('show');
            };
            reader.readAsDataURL(file);
        }
    }
}

async function uploadHeartForm() {
    const fileInput = document.getElementById('heartImage');
    const resultBox = document.getElementById('heartResult');
    const loadingBox = document.getElementById('heartLoading');

    if (!fileInput || !fileInput.files.length) {
        alert('Please choose an ECG image (JPEG or PNG) to begin screening.');
        return;
    }

    const file = fileInput.files[0];
    const formData = new FormData();
    formData.append('file', file);

    const patient = getPatientProfile();
    if (patient) {
        if (patient.name) formData.append('patient_name', patient.name);
        if (patient.age) formData.append('patient_age', patient.age);
        if (patient.gender) formData.append('patient_gender', patient.gender);
    }

    if (loadingBox) loadingBox.classList.add('show');
    if (resultBox) resultBox.innerHTML = '';

    try {
        const response = await fetch(API_BASE + '/predict/heart', {
            method: 'POST',
            body: formData,
        });
        const data = await response.json();
        if (loadingBox) loadingBox.classList.remove('show');

        if (!response.ok) {
            resultBox.innerHTML = `
                <div class="emergency-card">
                    <div class="report-section-title"><i class="fa-solid fa-triangle-exclamation"></i> Analysis Failed</div>
                    <p>${data.detail || 'The ECG image could not be processed.'}</p>
                </div>
            `;
            return;
        }

        if (data.report) {
            renderReport(data.report, resultBox);
            saveReportToHistory(data.report);
            resultBox.scrollIntoView({ behavior: 'smooth' });
        }
    } catch (error) {
        if (loadingBox) loadingBox.classList.remove('show');
        resultBox.innerHTML = `
            <div class="emergency-card">
                <div class="report-section-title"><i class="fa-solid fa-triangle-exclamation"></i> Connection Error</div>
                <p>Could not connect to the cardiovascular AI prediction service. Please ensure the backend server is running.</p>
            </div>
        `;
    }
}

// --- PNEUMONIA (X-RAY) ---
function initPneumoniaUpload() {
    const fileInput = document.getElementById('xrayImage');
    const dropzone = document.getElementById('uploadDropzone');
    const previewCard = document.getElementById('filePreviewCard');
    const previewThumb = document.getElementById('previewThumb');
    const fileNameEl = document.getElementById('previewFileName');
    const fileSizeEl = document.getElementById('previewFileSize');

    if (!fileInput) return;

    if (dropzone) {
        dropzone.addEventListener('click', () => fileInput.click());
        dropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        });
        dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
            if (e.dataTransfer.files.length) {
                fileInput.files = e.dataTransfer.files;
                handleFileSelect(e.dataTransfer.files[0]);
            }
        });
    }

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) {
            handleFileSelect(fileInput.files[0]);
        }
    });

    function handleFileSelect(file) {
        if (!file) return;
        if (fileNameEl) fileNameEl.textContent = file.name;
        if (fileSizeEl) fileSizeEl.textContent = (file.size / (1024 * 1024)).toFixed(2) + ' MB';

        if (file.type.startsWith('image/')) {
            const reader = new FileReader();
            reader.onload = (e) => {
                if (previewThumb) previewThumb.src = e.target.result;
                if (previewCard) previewCard.classList.add('show');
            };
            reader.readAsDataURL(file);
        }
    }
}

async function uploadXray() {
    const fileInput = document.getElementById('xrayImage');
    const resultBox = document.getElementById('result');
    const loadingBox = document.getElementById('pneumoniaLoading');

    if (!fileInput || !fileInput.files.length) {
        alert('Please choose a Chest X-ray image (JPEG or PNG) to begin screening.');
        return;
    }

    const file = fileInput.files[0];
    const formData = new FormData();
    formData.append('file', file);

    const patient = getPatientProfile();
    if (patient) {
        if (patient.name) formData.append('patient_name', patient.name);
        if (patient.age) formData.append('patient_age', patient.age);
        if (patient.gender) formData.append('patient_gender', patient.gender);
    }

    if (loadingBox) loadingBox.classList.add('show');
    if (resultBox) resultBox.innerHTML = '';

    try {
        const response = await fetch(API_BASE + '/predict/pneumonia', {
            method: 'POST',
            body: formData,
        });
        const data = await response.json();
        if (loadingBox) loadingBox.classList.remove('show');

        if (!response.ok) {
            resultBox.innerHTML = `
                <div class="emergency-card">
                    <div class="report-section-title"><i class="fa-solid fa-triangle-exclamation"></i> Analysis Failed</div>
                    <p>${data.detail || 'The X-ray image could not be processed.'}</p>
                </div>
            `;
            return;
        }

        if (data.report) {
            renderReport(data.report, resultBox);
            saveReportToHistory(data.report);
            resultBox.scrollIntoView({ behavior: 'smooth' });
        }
    } catch (error) {
        if (loadingBox) loadingBox.classList.remove('show');
        resultBox.innerHTML = `
            <div class="emergency-card">
                <div class="report-section-title"><i class="fa-solid fa-triangle-exclamation"></i> Connection Error</div>
                <p>Could not connect to the pulmonary AI prediction service. Please ensure the backend server is running.</p>
            </div>
        `;
    }
}

// --- KIDNEY DISEASE (CT SCAN) ---
function initKidneyUpload() {
    const fileInput = document.getElementById('kidneyImage');
    const dropzone = document.getElementById('uploadDropzone');
    const previewCard = document.getElementById('filePreviewCard');
    const previewThumb = document.getElementById('previewThumb');
    const fileNameEl = document.getElementById('previewFileName');
    const fileSizeEl = document.getElementById('previewFileSize');

    if (!fileInput) return;

    if (dropzone) {
        dropzone.addEventListener('click', () => fileInput.click());
        dropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        });
        dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
            if (e.dataTransfer.files.length) {
                fileInput.files = e.dataTransfer.files;
                handleFileSelect(e.dataTransfer.files[0]);
            }
        });
    }

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) {
            handleFileSelect(fileInput.files[0]);
        }
    });

    function handleFileSelect(file) {
        if (!file) return;
        if (fileNameEl) fileNameEl.textContent = file.name;
        if (fileSizeEl) fileSizeEl.textContent = (file.size / (1024 * 1024)).toFixed(2) + ' MB';

        if (file.type.startsWith('image/')) {
            const reader = new FileReader();
            reader.onload = (e) => {
                if (previewThumb) previewThumb.src = e.target.result;
                if (previewCard) previewCard.classList.add('show');
            };
            reader.readAsDataURL(file);
        }
    }
}

async function uploadKidneyForm() {
    const fileInput = document.getElementById('kidneyImage');
    const resultBox = document.getElementById('kidneyResult');
    const loadingBox = document.getElementById('kidneyLoading');

    if (!fileInput || !fileInput.files.length) {
        alert('Please choose a Kidney CT Scan image (JPEG or PNG) to begin screening.');
        return;
    }

    const file = fileInput.files[0];
    const formData = new FormData();
    formData.append('file', file);

    const patient = getPatientProfile();
    if (patient) {
        if (patient.name) formData.append('patient_name', patient.name);
        if (patient.age) formData.append('patient_age', patient.age);
        if (patient.gender) formData.append('patient_gender', patient.gender);
    }

    if (loadingBox) loadingBox.classList.add('show');
    if (resultBox) resultBox.innerHTML = '';

    try {
        const response = await fetch(API_BASE + '/predict/kidney', {
            method: 'POST',
            body: formData,
        });
        const data = await response.json();
        if (loadingBox) loadingBox.classList.remove('show');

        if (!response.ok) {
            resultBox.innerHTML = `
                <div class="emergency-card">
                    <div class="report-section-title"><i class="fa-solid fa-triangle-exclamation"></i> Analysis Failed</div>
                    <p>${data.detail || 'The Kidney CT scan could not be processed.'}</p>
                </div>
            `;
            return;
        }

        if (data.report) {
            renderReport(data.report, resultBox);
            saveReportToHistory(data.report);
            resultBox.scrollIntoView({ behavior: 'smooth' });
        }
    } catch (error) {
        if (loadingBox) loadingBox.classList.remove('show');
        resultBox.innerHTML = `
            <div class="emergency-card">
                <div class="report-section-title"><i class="fa-solid fa-triangle-exclamation"></i> Connection Error</div>
                <p>Could not connect to the renal AI prediction service. Please ensure the backend server is running.</p>
            </div>
        `;
    }
}

// --- BRAIN DISEASE (MRI SCAN) ---
function initBrainUpload() {
    const fileInput = document.getElementById('brainImage');
    const dropzone = document.getElementById('uploadDropzone');
    const previewCard = document.getElementById('filePreviewCard');
    const previewThumb = document.getElementById('previewThumb');
    const fileNameEl = document.getElementById('previewFileName');
    const fileSizeEl = document.getElementById('previewFileSize');

    if (!fileInput) return;

    if (dropzone) {
        dropzone.addEventListener('click', () => fileInput.click());
        dropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        });
        dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
            if (e.dataTransfer.files.length) {
                fileInput.files = e.dataTransfer.files;
                handleFileSelect(e.dataTransfer.files[0]);
            }
        });
    }

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) {
            handleFileSelect(fileInput.files[0]);
        }
    });

    function handleFileSelect(file) {
        if (!file) return;
        if (fileNameEl) fileNameEl.textContent = file.name;
        if (fileSizeEl) fileSizeEl.textContent = (file.size / (1024 * 1024)).toFixed(2) + ' MB';

        if (file.type.startsWith('image/')) {
            const reader = new FileReader();
            reader.onload = (e) => {
                if (previewThumb) previewThumb.src = e.target.result;
                if (previewCard) previewCard.classList.add('show');
            };
            reader.readAsDataURL(file);
        }
    }
}

async function uploadBrainForm() {
    const fileInput = document.getElementById('brainImage');
    const resultBox = document.getElementById('brainResult');
    const loadingBox = document.getElementById('brainLoading');

    if (!fileInput || !fileInput.files.length) {
        alert('Please choose a Brain MRI Scan image (JPEG or PNG) to begin screening.');
        return;
    }

    const file = fileInput.files[0];
    const formData = new FormData();
    formData.append('file', file);

    const patient = getPatientProfile();
    if (patient) {
        if (patient.name) formData.append('patient_name', patient.name);
        if (patient.age) formData.append('patient_age', patient.age);
        if (patient.gender) formData.append('patient_gender', patient.gender);
    }

    if (loadingBox) loadingBox.classList.add('show');
    if (resultBox) resultBox.innerHTML = '';

    try {
        const response = await fetch(API_BASE + '/predict/brain', {
            method: 'POST',
            body: formData,
        });
        const data = await response.json();
        if (loadingBox) loadingBox.classList.remove('show');

        if (!response.ok) {
            resultBox.innerHTML = `
                <div class="emergency-card">
                    <div class="report-section-title"><i class="fa-solid fa-triangle-exclamation"></i> Analysis Failed</div>
                    <p>${data.detail || 'The Brain MRI scan could not be processed.'}</p>
                </div>
            `;
            return;
        }

        if (data.report) {
            renderReport(data.report, resultBox);
            saveReportToHistory(data.report);
            resultBox.scrollIntoView({ behavior: 'smooth' });
        }
    } catch (error) {
        if (loadingBox) loadingBox.classList.remove('show');
        resultBox.innerHTML = `
            <div class="emergency-card">
                <div class="report-section-title"><i class="fa-solid fa-triangle-exclamation"></i> Connection Error</div>
                <p>Could not connect to the brain MRI AI prediction service. Please ensure the backend server is running.</p>
            </div>
        `;
    }
}

// --- LIVER DISEASE (CT SCAN) ---
function initLiverUpload() {
    const fileInput = document.getElementById('liverImage');
    const dropzone = document.getElementById('uploadDropzone');
    const previewCard = document.getElementById('filePreviewCard');
    const previewThumb = document.getElementById('previewThumb');
    const fileNameEl = document.getElementById('previewFileName');
    const fileSizeEl = document.getElementById('previewFileSize');

    if (!fileInput) return;

    if (dropzone) {
        dropzone.addEventListener('click', () => fileInput.click());
        dropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        });
        dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
            if (e.dataTransfer.files.length) {
                fileInput.files = e.dataTransfer.files;
                handleFileSelect(e.dataTransfer.files[0]);
            }
        });
    }

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) {
            handleFileSelect(fileInput.files[0]);
        }
    });

    function handleFileSelect(file) {
        if (!file) return;
        if (fileNameEl) fileNameEl.textContent = file.name;
        if (fileSizeEl) fileSizeEl.textContent = (file.size / (1024 * 1024)).toFixed(2) + ' MB';

        if (file.type.startsWith('image/')) {
            const reader = new FileReader();
            reader.onload = (e) => {
                if (previewThumb) previewThumb.src = e.target.result;
                if (previewCard) previewCard.classList.add('show');
            };
            reader.readAsDataURL(file);
        }
    }
}

async function uploadLiverForm() {
    const fileInput = document.getElementById('liverImage');
    const resultBox = document.getElementById('liverResult');
    const loadingBox = document.getElementById('liverLoading');

    if (!fileInput || !fileInput.files.length) {
        alert('Please choose a Liver CT Scan image (JPEG or PNG) to begin screening.');
        return;
    }

    const file = fileInput.files[0];
    const formData = new FormData();
    formData.append('file', file);

    const patient = getPatientProfile();
    if (patient) {
        if (patient.name) formData.append('patient_name', patient.name);
        if (patient.age) formData.append('patient_age', patient.age);
        if (patient.gender) formData.append('patient_gender', patient.gender);
    }

    if (loadingBox) loadingBox.classList.add('show');
    if (resultBox) resultBox.innerHTML = '';

    try {
        const response = await fetch(API_BASE + '/predict/liver', {
            method: 'POST',
            body: formData,
        });
        const data = await response.json();
        if (loadingBox) loadingBox.classList.remove('show');

        if (!response.ok) {
            resultBox.innerHTML = `
                <div class="emergency-card">
                    <div class="report-section-title"><i class="fa-solid fa-triangle-exclamation"></i> Analysis Failed</div>
                    <p>${data.detail || 'The Liver CT scan could not be processed.'}</p>
                </div>
            `;
            return;
        }

        if (data.report) {
            renderReport(data.report, resultBox);
            saveReportToHistory(data.report);
            resultBox.scrollIntoView({ behavior: 'smooth' });
        }
    } catch (error) {
        if (loadingBox) loadingBox.classList.remove('show');
        resultBox.innerHTML = `
            <div class="emergency-card">
                <div class="report-section-title"><i class="fa-solid fa-triangle-exclamation"></i> Connection Error</div>
                <p>Could not connect to the liver CT AI prediction service. Please ensure the backend server is running.</p>
            </div>
        `;
    }
}

// ---------------------------------------------------------
// 5. HUMAN-READABLE REPORT RENDERING (ZERO RAW JSON)
// ---------------------------------------------------------

let currentActiveReport = null;

function renderReport(report, container) {
    if (!report || !container) return;
    currentActiveReport = report;
    container.innerHTML = '';

    const wrapper = document.createElement('div');
    wrapper.className = 'report-container';
    wrapper.id = 'reportDocument';

    const p = report.patient || {};
    const pred = report.prediction || {};
    const dInfo = report.disease_information || {};
    const recOrMgmt = report.recovery_or_management || {};

    const isPos = pred.positive;
    const cardClass = isPos ? 'positive' : 'negative';
    const tagText = isPos ? 'Elevated Risk Detected' : 'Lower Risk Indicated';
    const riskClass = isPos ? 'risk-high' : 'risk-low';

    // 1. Action Bar (Top)
    const actionBar = document.createElement('div');
    actionBar.className = 'report-action-bar';
    actionBar.innerHTML = `
        <div class="brand-text">
            <i class="fa-solid fa-heart-pulse"></i>
            <span>MediVision AI • Clinical Decision Support Report</span>
        </div>
        <div class="report-btn-group">
            <button class="btn-report-action primary" onclick="printReportDoc()">
                <i class="fa-solid fa-print"></i> Print Report
            </button>
            <button class="btn-report-action" onclick="downloadReportDocPDF()">
                <i class="fa-solid fa-file-pdf"></i> Download PDF
            </button>
        </div>
    `;
    wrapper.appendChild(actionBar);

    // 2. Report Body
    const body = document.createElement('div');
    body.className = 'report-body';

    // Title Header
    const titleHeader = document.createElement('div');
    titleHeader.className = 'report-title-header';
    titleHeader.innerHTML = `
        <div>
            <h1>${report.disease} Screening Report</h1>
            <div class="report-subtitle">${report.screening_type}</div>
        </div>
        <div class="report-id-badge">
            <div>Report ID: <strong>${report.report_id}</strong></div>
            <div>Date: ${p.screening_date || 'Today'} • ${p.screening_time || ''}</div>
        </div>
    `;
    body.appendChild(titleHeader);

    // Patient Information Card
    const patientCard = document.createElement('div');
    patientCard.className = 'patient-info-card';
    patientCard.innerHTML = `
        <h3><i class="fa-solid fa-user"></i> Patient Information</h3>
        <div class="patient-grid">
            <div class="patient-field">
                <div class="label">Patient Name</div>
                <div class="value">${p.name || 'Anonymous'}</div>
            </div>
            <div class="patient-field">
                <div class="label">Age</div>
                <div class="value">${p.age || 'Not specified'}</div>
            </div>
            <div class="patient-field">
                <div class="label">Gender</div>
                <div class="value">${p.gender || 'Not specified'}</div>
            </div>
            <div class="patient-field">
                <div class="label">Screening Modality</div>
                <div class="value">${report.disease} AI Model</div>
            </div>
        </div>
    `;
    body.appendChild(patientCard);

    // Prediction Summary Card
    const resultCard = document.createElement('div');
    resultCard.className = `result-card ${cardClass}`;
    resultCard.innerHTML = `
        <div class="result-header">
            <span class="result-tag">${tagText}</span>
            <div class="result-metrics">
                <div class="metric-pill ${riskClass}">
                    <i class="fa-solid fa-shield-halved"></i>
                    Risk Level: <strong>${pred.risk_level}</strong>
                </div>
                ${pred.probability !== null && pred.probability !== undefined ? `
                <div class="metric-pill">
                    <i class="fa-solid fa-chart-pie"></i>
                    Model-estimated probability: <strong>${pred.probability}%</strong>
                </div>` : ''}
            </div>
        </div>
        <h2>${pred.status_title}</h2>
        <p class="plain-summary">${pred.plain_summary}</p>
        <div class="notice-banner">
            <i class="fa-solid fa-circle-info"></i>
            <span>${pred.notice}</span>
        </div>
    `;
    body.appendChild(resultCard);

    // Assessment & Input Summary (ZERO RAW JSON)
    if (report.assessment_summary && report.assessment_summary.length > 0) {
        const inputSec = document.createElement('div');
        inputSec.className = 'report-section';
        inputSec.innerHTML = `
            <div class="report-section-title">
                <i class="fa-solid fa-clipboard-check"></i>
                Screening Assessment & Submitted Parameters
            </div>
            <div class="assessment-table">
                ${report.assessment_summary.map(item => `
                    <div class="assessment-row">
                        <span class="param-name">${item.label}</span>
                        <span class="param-value">${item.value}</span>
                    </div>
                `).join('')}
            </div>
        `;
        body.appendChild(inputSec);
    }

    // Key Influencing Factors (if available)
    if (report.factors_considered && report.factors_considered.length > 0) {
        const factorsSec = document.createElement('div');
        factorsSec.className = 'report-section';
        factorsSec.innerHTML = `
            <div class="report-section-title">
                <i class="fa-solid fa-microscope"></i>
                Key Clinical Factors Evaluated
            </div>
            <ul class="report-list">
                ${report.factors_considered.map(f => `<li>${f}</li>`).join('')}
            </ul>
        `;
        body.appendChild(factorsSec);
    }

    // Disease Overview & Plain Description
    const overviewSec = document.createElement('div');
    overviewSec.className = 'report-section';
    overviewSec.innerHTML = `
        <div class="report-section-title">
            <i class="fa-solid fa-book-medical"></i>
            Understanding ${report.disease}
        </div>
        <p style="margin-bottom: 12px; color: var(--neutral-700);">${dInfo.description || ''}</p>
        <div style="font-size: 13px; color: var(--neutral-500); font-weight: 500;">
            <i class="fa-solid fa-user-doctor"></i> Medical Specialty: <strong>${dInfo.specialty || 'General Medicine'}</strong>
        </div>
    `;
    body.appendChild(overviewSec);

    // Common Symptoms & Risk Factors Grid
    const sympSec = document.createElement('div');
    sympSec.className = 'report-section';
    sympSec.innerHTML = `
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 24px;">
            <div>
                <div class="report-section-title" style="font-size: 16px;">
                    <i class="fa-solid fa-stethoscope"></i> Common Symptoms
                </div>
                <ul class="report-list">
                    ${(report.symptoms || []).map(s => `<li>${s}</li>`).join('')}
                </ul>
            </div>
            <div>
                <div class="report-section-title" style="font-size: 16px;">
                    <i class="fa-solid fa-triangle-exclamation"></i> Common Risk Factors
                </div>
                <ul class="report-list">
                    ${(report.risk_factors || []).map(r => `<li>${r}</li>`).join('')}
                </ul>
            </div>
        </div>
    `;
    body.appendChild(sympSec);

    // Recommended Next Steps (Numbered, Actionable)
    if (report.recommended_next_steps && report.recommended_next_steps.length > 0) {
        const nextStepsSec = document.createElement('div');
        nextStepsSec.className = 'report-section';
        nextStepsSec.innerHTML = `
            <div class="report-section-title">
                <i class="fa-solid fa-list-check"></i>
                Recommended Next Steps
            </div>
            <div class="step-cards">
                ${report.recommended_next_steps.map((step, idx) => `
                    <div class="step-card">
                        <div class="step-number">${idx + 1}</div>
                        <div class="step-text">${step}</div>
                    </div>
                `).join('')}
            </div>
        `;
        body.appendChild(nextStepsSec);
    }

    // Treatment & Clinical Management
    if (report.treatment_and_management && report.treatment_and_management.length > 0) {
        const treatSec = document.createElement('div');
        treatSec.className = 'report-section';
        treatSec.innerHTML = `
            <div class="report-section-title">
                <i class="fa-solid fa-hand-holding-medical"></i>
                Treatment & Clinical Management Overview
            </div>
            <ul class="report-list">
                ${report.treatment_and_management.map(t => `<li>${t}</li>`).join('')}
            </ul>
        `;
        body.appendChild(treatSec);
    }

    // Recovery or Long-Term Management
    if (recOrMgmt.points && recOrMgmt.points.length > 0) {
        const recSec = document.createElement('div');
        recSec.className = 'report-section';
        recSec.innerHTML = `
            <div class="report-section-title">
                <i class="fa-solid fa-bed-pulse"></i>
                ${recOrMgmt.title || 'Recovery & Health Guidance'}
            </div>
            <ul class="report-list">
                ${recOrMgmt.points.map(pt => `<li>${pt}</li>`).join('')}
            </ul>
        `;
        body.appendChild(recSec);
    }

    // Lifestyle Recommendations
    if (report.lifestyle_recommendations && report.lifestyle_recommendations.length > 0) {
        const lifeSec = document.createElement('div');
        lifeSec.className = 'report-section';
        lifeSec.innerHTML = `
            <div class="report-section-title">
                <i class="fa-solid fa-heart-circle-check"></i>
                Lifestyle & Preventive Recommendations
            </div>
            <ul class="report-list lifestyle">
                ${report.lifestyle_recommendations.map(l => `<li>${l}</li>`).join('')}
            </ul>
        `;
        body.appendChild(lifeSec);
    }

    // Emergency Warning Signs (High Visibility)
    if (report.warning_signs && report.warning_signs.length > 0) {
        const warnSec = document.createElement('div');
        warnSec.className = 'emergency-card';
        warnSec.innerHTML = `
            <div class="report-section-title">
                <i class="fa-solid fa-triangle-exclamation"></i>
                When to Seek Immediate Medical Help
            </div>
            <ul class="report-list">
                ${report.warning_signs.map(w => `<li>${w}</li>`).join('')}
            </ul>
        `;
        body.appendChild(warnSec);
    }

    // Follow-up Guidance
    if (report.follow_up && report.follow_up.length > 0) {
        const followSec = document.createElement('div');
        followSec.className = 'report-section';
        followSec.innerHTML = `
            <div class="report-section-title">
                <i class="fa-solid fa-calendar-check"></i>
                Follow-Up & Clinical Monitoring
            </div>
            <ul class="report-list">
                ${report.follow_up.map(f => `<li>${f}</li>`).join('')}
            </ul>
        `;
        body.appendChild(followSec);
    }

    // Legal / Medical Disclaimer
    const discSec = document.createElement('div');
    discSec.className = 'disclaimer-card';
    discSec.innerHTML = `
        <h4><i class="fa-solid fa-shield-halved"></i> Important Medical Notice</h4>
        <p>${report.medical_disclaimer}</p>
    `;
    body.appendChild(discSec);

    wrapper.appendChild(body);
    container.appendChild(wrapper);
}

// ---------------------------------------------------------
// 6. HISTORY PERSISTENCE & MANAGEMENT
// ---------------------------------------------------------

function saveReportToHistory(report) {
    try {
        const existing = JSON.parse(localStorage.getItem(HISTORY_STORAGE_KEY) || '[]');
        const summaryItem = {
            report_id: report.report_id,
            disease: report.disease,
            date: report.patient?.screening_date || new Date().toLocaleDateString(),
            patient_name: report.patient?.name || 'Anonymous',
            positive: report.prediction?.positive,
            probability: report.prediction?.probability,
            risk_level: report.prediction?.risk_level,
            report_full: report
        };
        existing.unshift(summaryItem);
        // keep last 20 reports
        const trimmed = existing.slice(0, 20);
        localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(trimmed));
    } catch (e) {
        console.error('Failed to save report history', e);
    }
}

function loadHistoryTable() {
    const tableBody = document.getElementById('historyTableBody');
    if (!tableBody) return;

    try {
        const list = JSON.parse(localStorage.getItem(HISTORY_STORAGE_KEY) || '[]');
        if (list.length === 0) {
            tableBody.innerHTML = `
                <tr>
                    <td colspan="6" style="text-align: center; color: var(--neutral-500); padding: 30px;">
                        No previous screening reports found. Start a screening to see history here.
                    </td>
                </tr>
            `;
            return;
        }

        tableBody.innerHTML = list.map((item, idx) => `
            <tr>
                <td><strong>${item.date}</strong></td>
                <td>${item.patient_name}</td>
                <td>${item.disease}</td>
                <td>
                    <span class="module-tag" style="background: ${item.positive ? 'var(--danger-100); color: var(--danger-700);' : 'var(--success-100); color: var(--success-700);'}">
                        ${item.positive ? 'Elevated Risk' : 'Lower Risk'}
                    </span>
                </td>
                <td>${item.probability !== null && item.probability !== undefined ? item.probability + '%' : 'N/A'}</td>
                <td>
                    <button class="btn-module" style="padding: 6px 12px; font-size: 12px; display: inline-flex;" onclick="viewHistoricReport(${idx})">
                        <i class="fa-solid fa-file-lines"></i> View Report
                    </button>
                </td>
            </tr>
        `).join('');
    } catch (e) {
        console.error('Failed to load history', e);
    }
}

function viewHistoricReport(index) {
    try {
        const list = JSON.parse(localStorage.getItem(HISTORY_STORAGE_KEY) || '[]');
        const item = list[index];
        if (item && item.report_full) {
            const container = document.getElementById('historyReportContainer');
            if (container) {
                renderReport(item.report_full, container);
                container.scrollIntoView({ behavior: 'smooth' });
            }
        }
    } catch (e) {
        console.error('Failed to view historic report', e);
    }
}

// ---------------------------------------------------------
// 7. PROFESSIONAL PRINT & PDF GENERATION
// ---------------------------------------------------------

function printReportDoc() {
    window.print();
}

function downloadReportDocPDF() {
    window.print();
}

// ---------------------------------------------------------
// 8. INITIALIZATION ON DOM READY
// ---------------------------------------------------------

document.addEventListener('DOMContentLoaded', () => {
    updatePatientBadges();
    initOnboarding();
    prefillDiseaseForms();
    initHeartUpload();
    initKidneyUpload();
    initPneumoniaUpload();
    initBrainUpload();
    initLiverUpload();
    loadHistoryTable();
});