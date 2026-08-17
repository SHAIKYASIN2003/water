document.addEventListener('DOMContentLoaded', () => {
    // -------------------------------------------------------------
    // 1. TAB NAVIGATION
    // -------------------------------------------------------------
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            tabButtons.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));

            btn.classList.add('active');
            const targetTab = btn.getAttribute('data-tab');
            document.getElementById(targetTab).classList.add('active');

            if (targetTab === 'tab-benchmark') {
                loadBenchmarkMetrics();
            }
        });
    });

    // -------------------------------------------------------------
    // 2. RANGE SLIDERS LIVE VALUES & PREDICTION
    // -------------------------------------------------------------
    const paramInputs = ['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity'];
    
    paramInputs.forEach(param => {
        const input = document.getElementById(param);
        const display = document.getElementById(`${param}-val`);
        if (input && display) {
            input.addEventListener('input', () => {
                display.textContent = parseFloat(input.value).toFixed(param === 'Hardness' || param === 'Solids' || param === 'Sulfate' || param === 'Conductivity' ? 0 : 2);
            });
        }
    });

    const resetBtn = document.getElementById('reset-params-btn');
    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            const defaults = {
                ph: 7.2, Hardness: 196, Solids: 22000, Chloramines: 7.1,
                Sulfate: 333, Conductivity: 426, Organic_carbon: 14.2,
                Trihalomethanes: 66.4, Turbidity: 3.9
            };
            Object.keys(defaults).forEach(key => {
                const input = document.getElementById(key);
                const display = document.getElementById(`${key}-val`);
                if (input && display) {
                    input.value = defaults[key];
                    display.textContent = defaults[key];
                }
            });
            analyzeWaterSample();
        });
    }

    const analyzeBtn = document.getElementById('analyze-btn');
    if (analyzeBtn) {
        analyzeBtn.addEventListener('click', analyzeWaterSample);
    }

    async function analyzeWaterSample() {
        const payload = {};
        paramInputs.forEach(param => {
            const input = document.getElementById(param);
            payload[param] = parseFloat(input.value);
        });

        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const res = await response.json();
            if (res.status === 'success') {
                renderAnalysisResults(res.data);
            }
        } catch (err) {
            console.error('Error analyzing sample:', err);
        }
    }

    function renderAnalysisResults(data) {
        // Risk Score & Gauge
        const scoreVal = document.getElementById('risk-score-value');
        const gaugeFill = document.getElementById('gauge-fill');
        const riskBadge = document.getElementById('risk-badge');
        const potabilityText = document.getElementById('potability-text');
        const confidenceText = document.getElementById('confidence-text');

        if (scoreVal) scoreVal.textContent = data.risk_score.toFixed(1);
        
        // Gauge Arc Calculation (251.2 max stroke-dashoffset)
        const scorePct = data.risk_score / 100.0;
        const dashoffset = 251.2 * (1.0 - scorePct);
        if (gaugeFill) {
            gaugeFill.style.strokeDashoffset = dashoffset;
            if (data.risk_score <= 25) gaugeFill.style.stroke = '#05ffa1';
            else if (data.risk_score <= 50) gaugeFill.style.stroke = '#ffd166';
            else if (data.risk_score <= 75) gaugeFill.style.stroke = '#f8961e';
            else gaugeFill.style.stroke = '#ff2a6d';
        }

        if (riskBadge) {
            riskBadge.textContent = data.risk_level;
            riskBadge.className = `risk-badge badge-${data.badge_color}`;
        }

        if (potabilityText) {
            potabilityText.textContent = data.potability_prediction;
            potabilityText.style.color = data.potability_prediction.includes('Potable') ? '#05ffa1' : '#ff2a6d';
        }

        if (confidenceText) {
            confidenceText.textContent = `Ensemble Confidence: ${(data.ensemble_confidence * 100).toFixed(1)}%`;
        }

        // Model Probabilities
        const probs = data.model_probabilities;
        updateProbBar('dnn', probs.DNN || 0);
        updateProbBar('tabnet', probs.TabNet || 0);
        updateProbBar('ft', probs['FT-Transformer'] || 0);
        updateProbBar('ensemble', probs.Ensemble || 0);

        // Violations
        const violationsList = document.getElementById('violations-list');
        if (violationsList) {
            if (data.violations && data.violations.length > 0) {
                violationsList.innerHTML = data.violations.map(v => `
                    <div class="violation-item">
                        <div class="violation-header">
                            <span><i class="fa-solid fa-triangle-exclamation"></i> ${v.parameter}</span>
                            <span>${v.value} (${v.status})</span>
                        </div>
                        <div>Threshold: ${v.threshold} | ${v.issue}</div>
                    </div>
                `).join('');
            } else {
                violationsList.innerHTML = `<div class="no-violations"><i class="fa-solid fa-circle-check"></i> All parameter levels comply with WHO standards.</div>`;
            }
        }

        // Remediation Directives
        const remediationsList = document.getElementById('remediations-list');
        if (remediationsList) {
            if (data.remediation_steps && data.remediation_steps.length > 0) {
                remediationsList.innerHTML = data.remediation_steps.map(step => `
                    <li><i class="fa-solid fa-circle-check"></i> ${step}</li>
                `).join('');
            }
        }
    }

    function updateProbBar(prefix, prob) {
        const valElem = document.getElementById(`${prefix}-prob-val`);
        const barElem = document.getElementById(`${prefix}-progress`);
        const pct = (prob * 100).toFixed(1);
        if (valElem) valElem.textContent = `${pct}%`;
        if (barElem) barElem.style.width = `${pct}%`;
    }

    // Run initial analysis
    analyzeWaterSample();

    // -------------------------------------------------------------
    // 3. BATCH CSV UPLOAD & PROCESSING
    // -------------------------------------------------------------
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('batch-file-input');
    const processBatchBtn = document.getElementById('process-batch-btn');
    const downloadReportBtn = document.getElementById('download-report-btn');
    let selectedFile = null;
    let batchDataResults = null;

    if (dropZone && fileInput) {
        dropZone.addEventListener('click', () => fileInput.click());
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('hover');
        });
        dropZone.addEventListener('dragleave', () => dropZone.classList.remove('hover'));
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('hover');
            if (e.dataTransfer.files.length) {
                selectedFile = e.dataTransfer.files[0];
                fileInput.files = e.dataTransfer.files;
                updateDropZoneText(selectedFile.name);
            }
        });

        fileInput.addEventListener('change', () => {
            if (fileInput.files.length) {
                selectedFile = fileInput.files[0];
                updateDropZoneText(selectedFile.name);
            }
        });
    }

    function updateDropZoneText(fileName) {
        dropZone.querySelector('p').innerHTML = `Selected File: <span>${fileName}</span>`;
        processBatchBtn.disabled = false;
    }

    if (processBatchBtn) {
        processBatchBtn.addEventListener('click', async () => {
            if (!selectedFile) return;
            const formData = new FormData();
            formData.append('file', selectedFile);

            processBatchBtn.disabled = true;
            processBatchBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Processing Batch...`;

            try {
                const response = await fetch('/api/batch', {
                    method: 'POST',
                    body: formData
                });
                const res = await response.json();
                if (res.status === 'success') {
                    batchDataResults = res.data;
                    renderBatchTable(res.data);
                    downloadReportBtn.style.display = 'inline-flex';
                }
            } catch (err) {
                alert('Batch processing failed. Ensure valid CSV format.');
            } finally {
                processBatchBtn.disabled = false;
                processBatchBtn.innerHTML = `<i class="fa-solid fa-bolt"></i> Run Batch Prediction & Risk Scoring`;
            }
        });
    }

    function renderBatchTable(data) {
        const container = document.getElementById('batch-results-container');
        const headRow = document.getElementById('batch-table-head');
        const body = document.getElementById('batch-table-body');
        if (!data || !data.length) return;

        container.style.display = 'block';
        const cols = Object.keys(data[0]);

        headRow.innerHTML = cols.map(c => `<th>${c}</th>`).join('');
        body.innerHTML = data.map(row => `
            <tr>
                ${cols.map(c => `<td>${typeof row[c] === 'number' ? row[c].toFixed(2) : row[c]}</td>`).join('')}
            </tr>
        `).join('');
    }

    if (downloadReportBtn) {
        downloadReportBtn.addEventListener('click', () => {
            if (!batchDataResults || !batchDataResults.length) return;
            const cols = Object.keys(batchDataResults[0]);
            let csvContent = cols.join(',') + '\n';

            batchDataResults.forEach(row => {
                const line = cols.map(c => `"${row[c]}"`).join(',');
                csvContent += line + '\n';
            });

            const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = 'water_quality_risk_report.csv';
            a.click();
        });
    }

    // -------------------------------------------------------------
    // 4. MODEL BENCHMARK METRICS
    // -------------------------------------------------------------
    async function loadBenchmarkMetrics() {
        try {
            const response = await fetch('/api/benchmark');
            const res = await response.json();
            if (res.status === 'success') {
                renderBenchmarkTable(res.metrics);
            }
        } catch (err) {
            console.error('Failed to load benchmark metrics:', err);
        }
    }

    function renderBenchmarkTable(metrics) {
        const body = document.getElementById('benchmark-table-body');
        if (!body) return;

        const rows = Object.keys(metrics).map(mName => {
            const m = metrics[mName];
            return `
                <tr>
                    <td><strong>${mName}</strong></td>
                    <td><span class="val-display">${(m.accuracy * 100).toFixed(2)}%</span></td>
                    <td>${(m.precision * 100).toFixed(2)}%</td>
                    <td>${(m.recall * 100).toFixed(2)}%</td>
                    <td>${m.f1_score.toFixed(4)}</td>
                    <td><strong>${m.roc_auc.toFixed(4)}</strong></td>
                    <td>${m.optimal_threshold || 0.50}</td>
                </tr>
            `;
        }).join('');

        body.innerHTML = rows;
    }
});
