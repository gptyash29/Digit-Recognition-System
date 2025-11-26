// Hindi Character Predictor JavaScript

class HindiCharacterPredictor {
    constructor() {
        this.canvas = document.getElementById('drawingCanvas');
        this.ctx = this.canvas.getContext('2d');
        this.isDrawing = false;
        this.undoStack = [];
        this.brushSize = 10;
        this.realTimeMode = false;
        this.predictionTimeout = null;
        this.predictionDelay = 500;
        this.predictionHistory = [];
        
        this.initCanvas();
        this.bindEvents();
    }

    initCanvas() {
        this.ctx.lineCap = 'round';
        this.ctx.lineJoin = 'round';
        this.ctx.strokeStyle = '#000';
        this.ctx.lineWidth = this.brushSize;
        
        this.ctx.fillStyle = '#fff';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        
        this.saveState();
    }

    bindEvents() {
        // Canvas events
        this.canvas.addEventListener('mousedown', this.startDrawing.bind(this));
        this.canvas.addEventListener('mousemove', this.draw.bind(this));
        this.canvas.addEventListener('mouseup', this.stopDrawing.bind(this));
        this.canvas.addEventListener('mouseout', this.stopDrawing.bind(this));

        // Touch events
        this.canvas.addEventListener('touchstart', this.handleTouch.bind(this));
        this.canvas.addEventListener('touchmove', this.handleTouch.bind(this));
        this.canvas.addEventListener('touchend', this.stopDrawing.bind(this));

        // Control events
        document.getElementById('brushSize').addEventListener('input', this.updateBrushSize.bind(this));
        document.getElementById('clearCanvas').addEventListener('click', this.clearCanvas.bind(this));
        document.getElementById('undoBtn').addEventListener('click', this.undo.bind(this));
        document.getElementById('predictBtn').addEventListener('click', this.predictCharacter.bind(this));
        document.getElementById('realTimeBtn').addEventListener('click', this.toggleRealTime.bind(this));
        document.getElementById('realTimeDelay').addEventListener('input', this.updateDelay.bind(this));
    }

    getMousePos(e) {
        const rect = this.canvas.getBoundingClientRect();
        return {
            x: e.clientX - rect.left,
            y: e.clientY - rect.top
        };
    }

    handleTouch(e) {
        e.preventDefault();
        const touch = e.touches[0];
        const mouseEvent = new MouseEvent(e.type === 'touchstart' ? 'mousedown' : 
                                        e.type === 'touchmove' ? 'mousemove' : 'mouseup', {
            clientX: touch.clientX,
            clientY: touch.clientY
        });
        this.canvas.dispatchEvent(mouseEvent);
    }

    startDrawing(e) {
        this.isDrawing = true;
        const pos = this.getMousePos(e);
        this.ctx.beginPath();
        this.ctx.moveTo(pos.x, pos.y);
    }

    draw(e) {
        if (!this.isDrawing) return;
        
        const pos = this.getMousePos(e);
        this.ctx.lineTo(pos.x, pos.y);
        this.ctx.stroke();

        if (this.realTimeMode && document.getElementById('autoPredict').checked) {
            this.scheduleRealTimePrediction();
        }
    }

    stopDrawing() {
        if (this.isDrawing) {
            this.isDrawing = false;
            this.saveState();
            
            if (this.realTimeMode && document.getElementById('autoPredict').checked) {
                this.scheduleRealTimePrediction();
            }
        }
    }

    scheduleRealTimePrediction() {
        if (this.predictionTimeout) {
            clearTimeout(this.predictionTimeout);
        }
        
        this.predictionTimeout = setTimeout(() => {
            this.predictCharacter();
        }, this.predictionDelay);
    }

    saveState() {
        this.undoStack.push(this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height));
        if (this.undoStack.length > 10) {
            this.undoStack.shift();
        }
    }

    undo() {
        if (this.undoStack.length > 1) {
            this.undoStack.pop();
            const previousState = this.undoStack[this.undoStack.length - 1];
            this.ctx.putImageData(previousState, 0, 0);
        }
    }

    clearCanvas() {
        this.ctx.fillStyle = '#fff';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        this.saveState();
        this.clearPredictionResult();
    }

    updateBrushSize() {
        this.brushSize = document.getElementById('brushSize').value;
        document.getElementById('brushSizeValue').textContent = this.brushSize;
        this.ctx.lineWidth = this.brushSize;
    }

    updateDelay() {
        this.predictionDelay = document.getElementById('realTimeDelay').value;
        document.getElementById('delayValue').textContent = this.predictionDelay;
    }

    toggleRealTime() {
        this.realTimeMode = !this.realTimeMode;
        const btn = document.getElementById('realTimeBtn');
        
        if (this.realTimeMode) {
            btn.innerHTML = '<i class="fas fa-stop me-2"></i>Stop Real-time';
            btn.classList.replace('btn-info', 'btn-warning');
            utils.showToast('Real-time mode enabled', 'info');
        } else {
            btn.innerHTML = '<i class="fas fa-bolt me-2"></i>Real-time Mode';
            btn.classList.replace('btn-warning', 'btn-info');
            if (this.predictionTimeout) {
                clearTimeout(this.predictionTimeout);
            }
            utils.showToast('Real-time mode disabled', 'info');
        }
    }

    isCanvasEmpty() {
        const pixelBuffer = new Uint32Array(
            this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height).data.buffer
        );
        return !pixelBuffer.some(color => color !== 0xffffffff);
    }

    async predictCharacter() {
        if (this.isCanvasEmpty()) {
            if (!this.realTimeMode) {
                utils.showToast('Please draw a character first!', 'warning');
            }
            return;
        }

        const imageData = this.canvas.toDataURL('image/png');
        
        try {
            const btn = document.getElementById('predictBtn');
            const originalHtml = btn.innerHTML;
            btn.disabled = true;
            btn.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Predicting...';
            
            const response = await fetch('/api/hindi/predict/', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-CSRFToken': utils.getCSRFToken()
                },
                body: JSON.stringify({
                    image: imageData
                })
            });

            const result = await response.json();
            
            if (result.success) {
                this.displayPredictionResult(result);
                this.displayTop5Predictions(result.top5_predictions);
                this.addToPredictionHistory(result);
            } else {
                this.showStatus(result.message, 'error');
            }
            
            btn.disabled = false;
            btn.innerHTML = originalHtml;
        } catch (error) {
            this.showStatus('Error predicting character: ' + error.message, 'error');
            document.getElementById('predictBtn').disabled = false;
            document.getElementById('predictBtn').innerHTML = '<i class="fas fa-magic me-2"></i>Predict Character';
        }
    }

    displayPredictionResult(result) {
        const resultDiv = document.getElementById('predictionResult');
        const showConfidence = document.getElementById('showConfidence').checked;
        
        let confidenceClass = 'text-success';
        if (result.confidence < 50) confidenceClass = 'text-danger';
        else if (result.confidence < 80) confidenceClass = 'text-warning';

        resultDiv.innerHTML = `
            <div class="prediction-display">
                <div class="predicted-character display-1 text-primary mb-3" style="font-size: 6em;">
                    ${result.predicted_character}
                </div>
                <p class="text-muted mb-2">${this.getCharacterName(result.predicted_character)}</p>
                ${showConfidence ? `
                    <div class="confidence-score">
                        <h5 class="${confidenceClass}">
                            ${result.confidence}% Confident
                        </h5>
                        <div class="progress mb-2">
                            <div class="progress-bar ${confidenceClass.replace('text-', 'bg-')}" 
                                 style="width: ${result.confidence}%"></div>
                        </div>
                    </div>
                ` : ''}
            </div>
        `;
    }

    displayTop5Predictions(predictions) {
        const top5Div = document.getElementById('top5Predictions');
        
        if (!predictions || predictions.length === 0) {
            top5Div.innerHTML = '<p class="text-muted text-center">No predictions available</p>';
            return;
        }

        let html = '<div class="list-group list-group-flush">';
        predictions.forEach((pred, index) => {
            const colorClass = index === 0 ? 'bg-success' : 'bg-secondary';
            html += `
                <div class="list-group-item d-flex justify-content-between align-items-center">
                    <div>
                        <span class="fs-4 me-2">${pred.character}</span>
                        <small class="text-muted">${this.getCharacterName(pred.character)}</small>
                    </div>
                    <span class="badge ${colorClass}">${pred.probability.toFixed(1)}%</span>
                </div>
            `;
        });
        html += '</div>';
        
        top5Div.innerHTML = html;
    }

    getCharacterName(char) {
        const names = {
            'क': 'ka', 'ख': 'kha', 'ग': 'ga', 'घ': 'gha', 'ङ': 'nga',
            'च': 'cha', 'छ': 'chha', 'ज': 'ja', 'झ': 'jha', 'ञ': 'nya',
            'ट': 'ta', 'ठ': 'tha', 'ड': 'da', 'ढ': 'dha', 'ण': 'na',
            'त': 'ta', 'थ': 'tha', 'द': 'da', 'ध': 'dha', 'न': 'na',
            'प': 'pa', 'फ': 'pha', 'ब': 'ba', 'भ': 'bha', 'म': 'ma',
            'य': 'ya', 'र': 'ra', 'ल': 'la', 'व': 'va',
            'श': 'sha', 'ष': 'sha', 'स': 'sa', 'ह': 'ha',
            'क्ष': 'ksha', 'त्र': 'tra', 'ज्ञ': 'gya'
        };
        return names[char] || '';
    }

    addToPredictionHistory(result) {
        this.predictionHistory.unshift({
            character: result.predicted_character,
            confidence: result.confidence,
            timestamp: new Date()
        });
        
        if (this.predictionHistory.length > 10) {
            this.predictionHistory = this.predictionHistory.slice(0, 10);
        }
        
        this.updatePredictionHistoryDisplay();
    }

    updatePredictionHistoryDisplay() {
        const historyDiv = document.getElementById('predictionHistory');
        
        if (this.predictionHistory.length === 0) {
            historyDiv.innerHTML = '<p class="text-muted text-center small">No predictions yet</p>';
            return;
        }
        
        const historyHtml = this.predictionHistory.map(pred => {
            const confidenceClass = pred.confidence >= 80 ? 'success' : 
                                  pred.confidence >= 50 ? 'warning' : 'danger';
            const timeStr = pred.timestamp.toLocaleTimeString().slice(0, 5);
            
            return `
                <div class="d-flex justify-content-between align-items-center mb-1 p-2 bg-light rounded">
                    <div>
                        <span class="fw-bold fs-5 me-2">${pred.character}</span>
                        <small class="text-muted">${timeStr}</small>
                    </div>
                    <span class="badge bg-${confidenceClass}">${pred.confidence.toFixed(0)}%</span>
                </div>
            `;
        }).join('');
        
        historyDiv.innerHTML = historyHtml;
    }

    clearPredictionResult() {
        document.getElementById('predictionResult').innerHTML = `
            <div class="text-muted">
                <i class="fas fa-question-circle fa-3x mb-3"></i>
                <p>Draw a character and click predict to see results</p>
            </div>
        `;
        
        document.getElementById('top5Predictions').innerHTML = `
            <p class="text-muted text-center">No predictions yet</p>
        `;
    }

    showStatus(message, type) {
        const statusDiv = document.getElementById('statusMessage');
        const alertClass = type === 'success' ? 'alert-success' : 'alert-danger';
        const icon = type === 'success' ? 'fa-check-circle' : 'fa-exclamation-circle';
        
        statusDiv.innerHTML = `
            <div class="alert ${alertClass} alert-dismissible fade show">
                <i class="fas ${icon} me-2"></i>${message}
                <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
            </div>
        `;
        
        if (type === 'success') {
            setTimeout(() => {
                const alert = statusDiv.querySelector('.alert');
                if (alert) {
                    const bsAlert = new bootstrap.Alert(alert);
                    bsAlert.close();
                }
            }, 3000);
        }
    }
}

// Initialize the Hindi character predictor when page loads
document.addEventListener('DOMContentLoaded', () => {
    new HindiCharacterPredictor();
    console.log('🇮🇳 Hindi Character Predictor initialized');
});