"""
Production-Grade Real-Time Subtitle System 
Using Parakeet/Canary via onnx-asr (NO NeMo required!)
Works perfectly on Windows CPU - No dependency hell!
"""

import asyncio
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn
from typing import Optional
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Real-Time Subtitle System")

# Global model instance
model = None
SAMPLE_RATE = 16000
CHUNK_DURATION = 3.0  # Process 3 second chunks
OVERLAP = 0.5


class AudioBuffer:
    """Handles audio buffering with overlap"""
    
    def __init__(self, chunk_duration: float = 3.0, overlap: float = 0.5):
        self.chunk_duration = chunk_duration
        self.overlap = overlap
        self.buffer = []
        self.chunk_size = int(SAMPLE_RATE * chunk_duration)
        self.overlap_size = int(SAMPLE_RATE * overlap)
        
    def add_audio(self, audio_data: np.ndarray) -> Optional[np.ndarray]:
        """Add audio data and return chunk if ready"""
        self.buffer.extend(audio_data)
        
        if len(self.buffer) >= self.chunk_size:
            chunk = np.array(self.buffer[:self.chunk_size], dtype=np.float32)
            self.buffer = self.buffer[self.chunk_size - self.overlap_size:]
            return chunk
        return None
    
    def get_remaining(self) -> Optional[np.ndarray]:
        """Get any remaining audio in buffer"""
        if len(self.buffer) > 0:
            return np.array(self.buffer, dtype=np.float32)
        return None
    
    def clear(self):
        """Clear the buffer"""
        self.buffer = []


class ONNXTranscriber:
    """Handles ONNX model (Parakeet/Canary) loading and transcription"""
    
    def __init__(self):
        self.model = None
        
    def load_model(self):
        """Load ONNX ASR model"""
        try:
            logger.info("Loading ONNX ASR model...")
            logger.info("This will download the model on first run (~2-3GB)")
            
            import onnx_asr
            
            # Choose your model:
            # Option 1: Parakeet TDT v3 (Multilingual, FASTEST, 25 languages including English)
            model_name = "nemo-parakeet-tdt-0.6b-v3"
            
            # Option 2: Canary 1B v2 (Multilingual, BEST ACCURACY, 25 languages)
            # model_name = "nemo-canary-1b-v2"
            
            # Option 3: Canary 180M Flash (Faster, 4 languages: en, de, fr, es)
            # model_name = "istupakov/canary-180m-flash-onnx"
            
            logger.info(f"Loading model: {model_name}")
            self.model = onnx_asr.load_model(model_name)
            
            logger.info("✅ Model loaded successfully!")
            logger.info(f"📝 Model: {model_name}")
            logger.info("⚡ Running on CPU with ONNX Runtime")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            logger.error("Make sure you have installed: pip install onnx-asr")
            return False
    
    def transcribe(self, audio_data: np.ndarray) -> str:
        """Transcribe audio chunk"""
        try:
            if self.model is None:
                return ""
            
            # Ensure audio is float32 and normalized
            if audio_data.dtype != np.float32:
                audio_data = audio_data.astype(np.float32)
            
            # Normalize audio to [-1, 1] range
            if np.abs(audio_data).max() > 1.0:
                audio_data = audio_data / np.abs(audio_data).max()
            
            # Transcribe with onnx-asr
            result = self.model.recognize(audio_data, sample_rate=SAMPLE_RATE)
            
            return result.strip()
            
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""


# Initialize transcriber
transcriber = ONNXTranscriber()


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    logger.info("🚀 Starting Real-Time Subtitle System...")
    success = transcriber.load_model()
    if not success:
        logger.error("Failed to load model. Server will run but transcription won't work.")


@app.get("/")
async def get_home():
    """Serve the main HTML page"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Real-Time Subtitle System</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                display: flex;
                justify-content: center;
                align-items: center;
                padding: 20px;
            }
            
            .container {
                background: white;
                border-radius: 20px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                padding: 40px;
                max-width: 800px;
                width: 100%;
            }
            
            h1 {
                color: #333;
                text-align: center;
                margin-bottom: 10px;
                font-size: 2em;
            }
            
            .subtitle {
                text-align: center;
                color: #666;
                margin-bottom: 30px;
            }
            
            .controls {
                display: flex;
                gap: 10px;
                justify-content: center;
                margin-bottom: 30px;
            }
            
            button {
                padding: 15px 30px;
                border: none;
                border-radius: 10px;
                font-size: 16px;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.3s;
            }
            
            #startBtn {
                background: #4CAF50;
                color: white;
            }
            
            #startBtn:hover {
                background: #45a049;
                transform: translateY(-2px);
            }
            
            #stopBtn {
                background: #f44336;
                color: white;
            }
            
            #stopBtn:hover {
                background: #da190b;
                transform: translateY(-2px);
            }
            
            button:disabled {
                opacity: 0.5;
                cursor: not-allowed;
                transform: none !important;
            }
            
            .status {
                text-align: center;
                padding: 10px;
                border-radius: 10px;
                margin-bottom: 20px;
                font-weight: 600;
            }
            
            .status.disconnected {
                background: #ffebee;
                color: #c62828;
            }
            
            .status.connected {
                background: #e8f5e9;
                color: #2e7d32;
            }
            
            .status.listening {
                background: #e3f2fd;
                color: #1565c0;
                animation: pulse 2s infinite;
            }
            
            @keyframes pulse {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.7; }
            }
            
            .transcript-box {
                background: #f5f5f5;
                border-radius: 10px;
                padding: 20px;
                min-height: 300px;
                max-height: 400px;
                overflow-y: auto;
                font-size: 18px;
                line-height: 1.6;
                color: #333;
            }
            
            .transcript-line {
                margin-bottom: 15px;
                padding: 10px;
                background: white;
                border-radius: 5px;
                border-left: 4px solid #667eea;
                animation: slideIn 0.3s;
            }
            
            @keyframes slideIn {
                from {
                    opacity: 0;
                    transform: translateX(-20px);
                }
                to {
                    opacity: 1;
                    transform: translateX(0);
                }
            }
            
            .timestamp {
                font-size: 12px;
                color: #999;
                margin-right: 10px;
            }
            
            .info {
                background: #fff3cd;
                border: 1px solid #ffc107;
                border-radius: 10px;
                padding: 15px;
                margin-top: 20px;
                font-size: 14px;
                color: #856404;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎤 Real-Time Subtitles</h1>
            <p class="subtitle">Powered by NVIDIA Parakeet (ONNX)</p>
            
            <div id="status" class="status disconnected">
                ⚫ Disconnected
            </div>
            
            <div class="controls">
                <button id="startBtn" onclick="startRecording()">
                    🎙️ Start Recording
                </button>
                <button id="stopBtn" onclick="stopRecording()" disabled>
                    ⏹️ Stop Recording
                </button>
            </div>
            
            <div id="transcript" class="transcript-box">
                <p style="text-align: center; color: #999;">
                    Click "Start Recording" to begin...
                </p>
            </div>
            
            <div class="info">
                <strong>💡 Tips:</strong>
                <ul style="margin-top: 10px; margin-left: 20px;">
                    <li>Allow microphone access when prompted</li>
                    <li>Speak clearly for best results</li>
                    <li>Works with Indian English accents</li>
                    <li>Processes audio in real-time on CPU</li>
                    <li>No GPU required - pure CPU processing!</li>
                </ul>
            </div>
        </div>
        
        <script>
            let ws = null;
            let mediaRecorder = null;
            let audioContext = null;
            let audioStream = null;
            
            const startBtn = document.getElementById('startBtn');
            const stopBtn = document.getElementById('stopBtn');
            const statusDiv = document.getElementById('status');
            const transcriptDiv = document.getElementById('transcript');
            
            function updateStatus(status, message) {
                statusDiv.className = `status ${status}`;
                statusDiv.textContent = message;
            }
            
            function addTranscript(text) {
                if (!text || text.trim() === '') return;
                
                const now = new Date();
                const timestamp = now.toLocaleTimeString();
                
                const line = document.createElement('div');
                line.className = 'transcript-line';
                line.innerHTML = `
                    <span class="timestamp">${timestamp}</span>
                    <span>${text}</span>
                `;
                
                if (transcriptDiv.querySelector('p')) {
                    transcriptDiv.innerHTML = '';
                }
                
                transcriptDiv.appendChild(line);
                transcriptDiv.scrollTop = transcriptDiv.scrollHeight;
            }
            
            async function startRecording() {
                try {
                    audioStream = await navigator.mediaDevices.getUserMedia({ 
                        audio: {
                            echoCancellation: true,
                            noiseSuppression: true,
                            sampleRate: 16000
                        } 
                    });
                    
                    ws = new WebSocket(`ws://${window.location.host}/ws`);
                    
                    ws.onopen = () => {
                        updateStatus('connected', '🟢 Connected');
                        
                        audioContext = new (window.AudioContext || window.webkitAudioContext)({
                            sampleRate: 16000
                        });
                        
                        const source = audioContext.createMediaStreamSource(audioStream);
                        const processor = audioContext.createScriptProcessor(4096, 1, 1);
                        
                        processor.onaudioprocess = (e) => {
                            if (ws.readyState === WebSocket.OPEN) {
                                const audioData = e.inputBuffer.getChannelData(0);
                                const int16Data = new Int16Array(audioData.length);
                                for (let i = 0; i < audioData.length; i++) {
                                    int16Data[i] = Math.max(-32768, Math.min(32767, audioData[i] * 32768));
                                }
                                ws.send(int16Data.buffer);
                            }
                        };
                        
                        source.connect(processor);
                        processor.connect(audioContext.destination);
                        
                        updateStatus('listening', '🔴 Listening...');
                        startBtn.disabled = true;
                        stopBtn.disabled = false;
                    };
                    
                    ws.onmessage = (event) => {
                        const data = JSON.parse(event.data);
                        if (data.text) {
                            addTranscript(data.text);
                        }
                    };
                    
                    ws.onerror = (error) => {
                        console.error('WebSocket error:', error);
                        updateStatus('disconnected', '❌ Connection Error');
                    };
                    
                    ws.onclose = () => {
                        updateStatus('disconnected', '⚫ Disconnected');
                        startBtn.disabled = false;
                        stopBtn.disabled = true;
                    };
                    
                } catch (error) {
                    console.error('Error starting recording:', error);
                    alert('Error accessing microphone. Please check permissions.');
                }
            }
            
            function stopRecording() {
                if (ws) {
                    ws.close();
                    ws = null;
                }
                
                if (audioContext) {
                    audioContext.close();
                    audioContext = null;
                }
                
                if (audioStream) {
                    audioStream.getTracks().forEach(track => track.stop());
                    audioStream = null;
                }
                
                updateStatus('disconnected', '⚫ Disconnected');
                startBtn.disabled = false;
                stopBtn.disabled = true;
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time audio streaming"""
    await websocket.accept()
    logger.info("New WebSocket connection established")
    
    buffer = AudioBuffer(chunk_duration=CHUNK_DURATION, overlap=OVERLAP)
    
    try:
        while True:
            data = await websocket.receive_bytes()
            audio_array = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            
            chunk = buffer.add_audio(audio_array)
            
            if chunk is not None:
                text = transcriber.transcribe(chunk)
                
                if text:
                    logger.info(f"Transcribed: {text}")
                    await websocket.send_json({"text": text})
    
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        remaining = buffer.get_remaining()
        if remaining is not None and len(remaining) > SAMPLE_RATE * 0.5:
            text = transcriber.transcribe(remaining)
            if text:
                try:
                    await websocket.send_json({"text": text})
                except:
                    pass


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": transcriber.model is not None,
        "timestamp": datetime.now().isoformat()
    }


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("Real-Time Subtitle System - ONNX (Windows Compatible!)")
    logger.info("=" * 60)
    
    uvicorn.run(
    app,
    host="127.0.0.1",  # Changed from 0.0.0.0
    port=8000,
    log_level="info"
)