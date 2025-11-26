// Hindi Character Collector JavaScript

class HindiCharacterCollector {
    constructor() {
        this.canvas = document.getElementById('drawingCanvas');
        this.ctx = this.canvas.getContext('2d');
        this.isDrawing = false;
        this.currentPath = [];
        this.undoStack = [];
        this.brushSize = 10;
        this.autoCollectMode = false;
        this.currentCharacter = 'क';
        this.currentCharacterIdx = 0;
        this.currentTranslit = 'ka';
        
        this.initCanvas();
        this.bindEvents();
    }

    initCanvas() {
        // Set up canvas properties
        this.ctx.lineCap = 'round';
        this.ctx.lineJoin = 'round';
        this.ctx.strokeStyle = '#000';
        this.ctx.lineWidth = this.brushSize;
        
        // Fill with white background
        this.ctx.fillStyle = '#fff';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        
        // Save initial state
        this.saveState();
    }

    bindEvents() {
        // Canvas drawing events
        this.canvas.addEventListener('mousedown', this.startDrawing.bind(this));
        this.canvas.addEventListener('mousemove', this.draw.bind(this));
        this.canvas.addEventListener('mouseup', this.stopDrawing.bind(this));
        this.canvas.addEventListener('mouseout', this.stopDrawing.bind(this));

        // Touch events for mobile
        this.canvas.addEventListener('touchstart', this.handleTouch.bind(this));
        this.canvas.addEventListener('touchmove', this.handleTouch.bind(this));
        this.canvas.addEventListener('touchend', this.stopDrawing.bind(this));

        // Control events
        document.getElementById('brushSize').addEventListener('input', this.updateBrushSize.bind(this));
        document.getElementById('clearCanvas').addEventListener('click', this.clearCanvas.bind(this));
        document.getElementById('undoBtn').addEventListener('click', this.undo.bind(this));
        document.getElementById('saveCharacter').addEventListener('click', this.saveCharacter.bind(this));
        document.getElementById('nextCharacter').addEventListener('click', this.nextCharacter.bind(this));
        document.getElementById('autoCollectBtn').addEventListener('click', this.toggleAutoCollect.bind(this));
        document.getElementById('showReference').addEventListener('click', this.showReference.bind(this));

        // Character selection buttons
        document.querySelectorAll('.hindi-char-btn').forEach(btn => {
            btn.addEventListener('click', this.selectCharacter.bind(this));
        });

        // Keyboard shortcuts
        document.addEventListener('keydown', this.handleKeyboard.bind(this));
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
        this.currentPath = [pos];
        this.ctx.beginPath();
        this.ctx.moveTo(pos.x, pos.y);
    }

    draw(e) {
        if (!this.isDrawing) return;
        
        const pos = this.getMousePos(e);
        this.currentPath.push(pos);
        
        this.ctx.lineTo(pos.x, pos.y);
        this.ctx.stroke();
    }

    stopDrawing() {
        if (this.isDrawing) {
            this.isDrawing = false;
            this.saveState();
        }
    }

    saveState() {
        this.undoStack.push(this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height));
        if (this.undoStack.length > 10) {
            this.undoStack.shift();
        }
    }

    undo() {
        if (this.undoStack.length > 1) {
            this.undoStack.pop(); // Remove current state
            const previousState = this.undoStack[this.undoStack.length - 1];
            this.ctx.putImageData(previousState, 0, 0);
        }
    }

    clearCanvas() {
        this.ctx.fillStyle = '#fff';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        this.saveState();
    }

    updateBrushSize() {
        this.brushSize = document.getElementById('brushSize').value;
        document.getElementById('brushSizeValue').textContent = this.brushSize;
        this.ctx.lineWidth = this.brushSize;
    }

    selectCharacter(e) {
        const btn = e.target;
        
        // Remove active class from all buttons
        document.querySelectorAll('.hindi-char-btn').forEach(b => {
            b.classList.remove('active');
        });
        
        // Add active class to clicked button
        btn.classList.add('active');
        
        // Update current character
        this.currentCharacter = btn.dataset.char;
        this.currentCharacterIdx = parseInt(btn.dataset.idx);
        this.currentTranslit = btn.dataset.translit;
        
        // Update display
        document.getElementById('currentCharacter').textContent = this.currentCharacter;
        document.getElementById('characterTranslit').textContent = this.currentTranslit;
        
        // Clear canvas for new character
        this.clearCanvas();
    }

    async saveCharacter() {
        const imageData = this.canvas.toDataURL('image/png');
        
        // Check if canvas is empty
        if (this.isCanvasEmpty()) {
            utils.showToast('Please draw the character first!', 'warning');
            return;
        }
        
        const btn = document.getElementById('saveCharacter');
        const originalHtml = btn.innerHTML;
        btn.disabled = true;
        btn.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Saving...';
        
        try {
            const response = await fetch('/api/hindi/save/', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-CSRFToken': utils.getCSRFToken()
                },
                body: JSON.stringify({
                    image: imageData,
                    character: this.currentCharacter
                })
            });

            const result = await response.json();
            
            if (result.success) {
                this.showStatus(result.message, 'success');
                this.clearCanvas();
                
                // Update statistics (reload specific stat)
                this.updateCharacterCount(this.currentCharacter);
                
                if (this.autoCollectMode) {
                    setTimeout(() => this.nextCharacter(), 1000);
                }
            } else {
                this.showStatus(result.message, 'error');
            }
        } catch (error) {
            this.showStatus('Error saving character: ' + error.message, 'error');
        } finally {
            btn.disabled = false;
            btn.innerHTML = originalHtml;
        }
    }

    isCanvasEmpty() {
        const pixelBuffer = new Uint32Array(
            this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height).data.buffer
        );
        return !pixelBuffer.some(color => color !== 0xffffffff);
    }

    updateCharacterCount(character) {
        // Simple reload for now - in production, use AJAX to update only the count
        setTimeout(() => {
            location.reload();
        }, 1500);
    }

    nextCharacter() {
        const buttons = Array.from(document.querySelectorAll('.hindi-char-btn'));
        let currentIndex = buttons.findIndex(btn => btn.classList.contains('active'));
        
        // Move to next character
        currentIndex = (currentIndex + 1) % buttons.length;
        buttons[currentIndex].click();
        
        this.clearCanvas();
    }

    toggleAutoCollect() {
        this.autoCollectMode = !this.autoCollectMode;
        const btn = document.getElementById('autoCollectBtn');
        
        if (this.autoCollectMode) {
            btn.innerHTML = '<i class="fas fa-stop me-2"></i>Stop Auto-collect';
            btn.classList.replace('btn-outline-success', 'btn-outline-danger');
            utils.showToast('Auto-collect mode enabled', 'info');
        } else {
            btn.innerHTML = '<i class="fas fa-magic me-2"></i>Auto-collect Mode';
            btn.classList.replace('btn-outline-danger', 'btn-outline-success');
            utils.showToast('Auto-collect mode disabled', 'info');
        }
    }

    showReference() {
        // Update modal content
        document.getElementById('refCharacter').textContent = this.currentCharacter;
        document.getElementById('largeCharDisplay').textContent = this.currentCharacter;
        document.getElementById('refCharName').textContent = `${this.currentCharacter} (${this.currentTranslit})`;
        
        // Get character-specific tips
        const tips = this.getWritingTips(this.currentCharacter);
        document.getElementById('writingTips').textContent = tips;
        
        // Show modal
        const modal = new bootstrap.Modal(document.getElementById('referenceModal'));
        modal.show();
    }

    getWritingTips(char) {
        const tips = {
            'क': 'Start with vertical line on right, then horizontal line, then curved bottom.',
            'ख': 'Draw horizontal line first, then vertical line with small loop at bottom.',
            'ग': 'Similar to क but with curved tail at bottom left.',
            'च': 'Start with top horizontal line, then curve down and hook at bottom.',
            'ज': 'Like च but with dot below.',
            'ट': 'Start with top horizontal line, then angular body.',
            'त': 'Top horizontal line, then vertical line down.',
            'द': 'Horizontal top line, curved body, vertical line.',
            'न': 'Top line, one vertical stroke down.',
            'प': 'Horizontal top, vertical left side, curved right.',
            'म': 'Horizontal top, two vertical strokes.',
            'य': 'Top line, curved down with tail.',
            'र': 'Small vertical hook.',
            'ल': 'Vertical line with curve at bottom.',
            'व': 'Curved character, starts from top.',
            'श': 'Three vertical lines with curves.',
            'स': 'Top curve, then vertical.',
            'ह': 'Vertical left, curve, vertical right.'
        };
        
        return tips[char] || 'Draw the character carefully, maintaining proper proportions and strokes.';
    }

    handleKeyboard(e) {
        // Space - Clear canvas
        if (e.code === 'Space' && !e.target.matches('input, textarea')) {
            e.preventDefault();
            this.clearCanvas();
        }
        
        // Enter - Save character
        if (e.code === 'Enter' && !e.target.matches('input, textarea')) {
            e.preventDefault();
            this.saveCharacter();
        }
        
        // Ctrl+Z - Undo
        if (e.ctrlKey && e.code === 'KeyZ') {
            e.preventDefault();
            this.undo();
        }
        
        // Ctrl+S - Save
        if (e.ctrlKey && e.code === 'KeyS') {
            e.preventDefault();
            this.saveCharacter();
        }
        
        // Arrow Right - Next character
        if (e.code === 'ArrowRight') {
            e.preventDefault();
            this.nextCharacter();
        }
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
        
        // Auto-hide success messages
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

// Initialize the Hindi character collector when page loads
document.addEventListener('DOMContentLoaded', () => {
    new HindiCharacterCollector();
    console.log('🇮🇳 Hindi Character Collector initialized');
});