"""
Flask REST API for Ticket Classification - Version 1.0
HYBRID APPROACH: Best of Both Worlds

Strategy (Based on Empirical Results):
- Type Classification: RoBERTa (85.7% accuracy)
- Queue Classification: Basic ML (60.4% accuracy, 100x faster)

This demonstrates intelligent model selection based on performance!

Author: Your Name
FYP: Ticket Classification System
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
import numpy as np
import logging
from datetime import datetime
import os
import time
import requests

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
API_VERSION = "1.0.0"
API_SECRET_KEY = os.getenv('API_SECRET_KEY', 'your-secret-key-change-this')

# Model paths - Auto-detect script location (works in VSCode!)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASIC_ML_PATH = os.path.join(SCRIPT_DIR, 'models', 'basic_ml')
ROBERTA_PATH = os.path.join(SCRIPT_DIR, 'models', 'roberta')

# Debug: Show paths
print(f"\n{'='*80}")
print(f"PATH CONFIGURATION")
print(f"{'='*80}")
print(f"Script Directory: {SCRIPT_DIR}")
print(f"Basic ML Path:    {BASIC_ML_PATH}")
print(f"RoBERTa Path:     {ROBERTA_PATH}")
print(f"{'='*80}\n")


class HybridTicketClassifier:
    """
    Hybrid classifier using best model for each task:
    - RoBERTa for Type (85.7% accuracy)
    - Basic ML for Queue (60.4% accuracy, 100x faster)
    """
    
    def __init__(self):
        """Initialize both model types"""
        logger.info("="*80)
        logger.info("LOADING HYBRID CLASSIFIER")
        logger.info("="*80)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Device: {self.device}")
        
        # Load RoBERTa for Type Classification
        try:
            logger.info("\n[1] Loading RoBERTa for Type Classification...")
            type_model_dir = os.path.join(ROBERTA_PATH, 'roberta_ticket_type')
            
            if not os.path.exists(type_model_dir):
                raise FileNotFoundError(f"Directory not found: {type_model_dir}")
            
            logger.info(f"   Loading from: {type_model_dir}")
            
            # CRITICAL FIX: Load encoder FIRST to get correct num_labels
            encoder_path = os.path.join(ROBERTA_PATH, 'roberta_type_label_encoder.pkl')
            self.roberta_type_encoder = joblib.load(encoder_path)
            num_labels = len(self.roberta_type_encoder.classes_)
            
            logger.info(f"   Detected {num_labels} classes: {list(self.roberta_type_encoder.classes_)}")
            
            # Load tokenizer
            self.roberta_type_tokenizer = RobertaTokenizer.from_pretrained(type_model_dir)
            
            # Load model WITH correct num_labels - THIS IS THE FIX!
            self.roberta_type_model = RobertaForSequenceClassification.from_pretrained(
                type_model_dir,
                num_labels=num_labels,  # ← THE CRITICAL FIX!
                use_safetensors=True
            )
            self.roberta_type_model.to(self.device)
            self.roberta_type_model.eval()
            
            logger.info(f"✓ RoBERTa Type model loaded (85.7% accuracy, {num_labels} classes)")
            self.has_roberta_type = True
            
        except Exception as e:
            logger.error(f"Failed to load RoBERTa Type model: {e}")
            logger.error(f"   Looking in: {ROBERTA_PATH}")
            self.has_roberta_type = False
        
        # Load Basic ML for Queue Classification
        try:
            logger.info("\n[2] Loading Basic ML for Queue Classification...")
            self.basic_queue_model = joblib.load(
                os.path.join(BASIC_ML_PATH, 'queue_classifier.pkl')
            )
            self.basic_queue_metadata = joblib.load(
                os.path.join(BASIC_ML_PATH, 'queue_metadata.pkl')
            )
            logger.info(f"✓ Basic ML Queue model loaded (60.4% accuracy, 100x faster)")
            self.has_basic_queue = True
        except Exception as e:
            logger.error(f"Failed to load Basic ML Queue model: {e}")
            self.has_basic_queue = False
        
        # Load fallback models
        self._load_fallback_models()
        
        logger.info("\n" + "="*80)
        logger.info("HYBRID CLASSIFIER READY")
        logger.info("Strategy: RoBERTa for Type, Basic ML for Queue")
        logger.info("="*80)
    
    def _load_fallback_models(self):
        """Load fallback models in case primary ones fail"""
        # Fallback: Basic ML for Type
        try:
            self.basic_type_model = joblib.load(
                os.path.join(BASIC_ML_PATH, 'ticket_type_classifier.pkl')
            )
            self.has_basic_type = True
            logger.info("✓ Fallback: Basic ML Type model loaded")
        except:
            self.has_basic_type = False
        
        # Fallback: RoBERTa for Queue (even though it's worse!)
        try:
            self.roberta_queue_tokenizer = RobertaTokenizer.from_pretrained(
                os.path.join(ROBERTA_PATH, 'roberta_queue')
            )
            self.roberta_queue_model = RobertaForSequenceClassification.from_pretrained(
                os.path.join(ROBERTA_PATH, 'roberta_queue')
            )
            self.roberta_queue_model.to(self.device)
            self.roberta_queue_model.eval()
            self.roberta_queue_encoder = joblib.load(
                os.path.join(ROBERTA_PATH, 'roberta_queue_label_encoder.pkl')
            )
            self.has_roberta_queue = True
            logger.info("✓ Fallback: RoBERTa Queue model loaded")
        except:
            self.has_roberta_queue = False
    
    def predict_type(self, text):
        """
        Predict ticket type using RoBERTa (best accuracy: 85.7%)
        """
        if not self.has_roberta_type:
            # Fallback to Basic ML
            if self.has_basic_type:
                prediction = self.basic_type_model.predict([text])[0]
                proba = self.basic_type_model.predict_proba([text])[0]
                confidence = float(max(proba))
                return {
                    'type': prediction,
                    'confidence': confidence,
                    'model': 'basic_ml_fallback'
                }
            return None
        
        # Use RoBERTa (primary model)
        inputs = self.roberta_type_tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt'
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.roberta_type_model(**inputs)
            logits = outputs.logits
        
        probs = torch.nn.functional.softmax(logits, dim=-1)
        probs = probs.cpu().numpy()[0]
        
        predicted_idx = np.argmax(probs)
        predicted_class = self.roberta_type_encoder.inverse_transform([predicted_idx])[0]
        confidence = float(probs[predicted_idx])
        
        return {
            'type': predicted_class,
            'confidence': confidence,
            'model': 'roberta'
        }
    
    def predict_queue(self, text):
        """
        Predict queue using Basic ML (best accuracy: 60.4%, 100x faster!)
        """
        if not self.has_basic_queue:
            # Fallback to RoBERTa (even though it's worse at 47.8%)
            if self.has_roberta_queue:
                inputs = self.roberta_queue_tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=128,
                    return_tensors='pt'
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.roberta_queue_model(**inputs)
                    logits = outputs.logits
                
                probs = torch.nn.functional.softmax(logits, dim=-1)
                probs = probs.cpu().numpy()[0]
                
                predicted_idx = np.argmax(probs)
                predicted_class = self.roberta_queue_encoder.inverse_transform([predicted_idx])[0]
                confidence = float(probs[predicted_idx])
                
                return {
                    'queue': predicted_class,
                    'confidence': confidence,
                    'model': 'roberta_fallback'
                }
            return None
        
        # Use Basic ML (primary model - best performance!)
        prediction = self.basic_queue_model.predict([text])[0]
        proba = self.basic_queue_model.predict_proba([text])[0]
        confidence = float(max(proba))
        
        return {
            'queue': prediction,
            'confidence': confidence,
            'model': 'basic_ml'
        }
    
    def classify_ticket(self, subject, body):
        """
        Complete ticket classification using hybrid approach
        """
        text = f"{subject} {body}"
        
        # Predict Type (RoBERTa)
        type_result = self.predict_type(text)
        if not type_result:
            return {'success': False, 'error': 'Type classification failed'}
        
        # Predict Queue (Basic ML)
        queue_result = self.predict_queue(text)
        if not queue_result:
            return {'success': False, 'error': 'Queue classification failed'}
        
        # Infer priority based on keywords (rule-based for now)
        priority = self._infer_priority(text)
        
        return {
            'success': True,
            'ticket_type': type_result['type'],
            'type_confidence': type_result['confidence'],
            'type_model': type_result['model'],
            'queue': queue_result['queue'],
            'queue_confidence': queue_result['confidence'],
            'queue_model': queue_result['model'],
            'priority': priority,
            'timestamp': datetime.utcnow().isoformat()
        }
    
    def _infer_priority(self, text):
        """Rule-based priority inference"""
        text_lower = text.lower()
        
        # High priority keywords
        high_priority = ['urgent', 'critical', 'down', 'broken', 'emergency', 'asap', 'immediately']
        if any(keyword in text_lower for keyword in high_priority):
            return 'high'
        
        # Low priority keywords
        low_priority = ['question', 'inquiry', 'wondering', 'when possible', 'no rush']
        if any(keyword in text_lower for keyword in low_priority):
            return 'low'
        
        # Default
        return 'medium'


# Initialize classifier
logger.info("Initializing Hybrid Ticket Classifier...")
classifier = HybridTicketClassifier()


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/', methods=['GET'])
def home():
    """API home page"""
    return jsonify({
        'name': 'Ticket Classification API - Hybrid Approach',
        'version': API_VERSION,
        'status': 'running',
        'strategy': {
            'type_classification': 'RoBERTa (85.7% accuracy)',
            'queue_classification': 'Basic ML (60.4% accuracy, 100x faster)',
            'priority': 'Rule-based'
        },
        'endpoints': {
            'health': '/health',
            'classify': '/api/classify (POST)',
            'webhook_zammad': '/api/webhook-zammad (POST)',
            'stats': '/api/stats (GET)'
        }
    })


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'models': {
            'roberta_type': classifier.has_roberta_type,
            'basic_ml_queue': classifier.has_basic_queue,
            'fallback_basic_type': classifier.has_basic_type,
            'fallback_roberta_queue': classifier.has_roberta_queue
        },
        'strategy': 'hybrid_best_of_both'
    })


@app.route('/api/classify', methods=['POST'])
def classify():
    """
    Classify a ticket using hybrid approach
    
    Request:
    {
        "subject": "Cannot login",
        "body": "Password reset not working"
    }
    
    Response:
    {
        "success": true,
        "ticket_type": "technical_issue",
        "type_confidence": 0.95,
        "type_model": "roberta",
        "queue": "Technical Support",
        "queue_confidence": 0.87,
        "queue_model": "basic_ml",
        "priority": "high"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'subject' not in data or 'body' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing required fields: subject, body'
            }), 400
        
        subject = data['subject']
        body = data['body']
        
        # Classify using hybrid approach
        start_time = time.time()
        result = classifier.classify_ticket(subject, body)
        inference_time = time.time() - start_time
        
        if result['success']:
            result['inference_time_ms'] = round(inference_time * 1000, 2)
            logger.info(f"Classified: {result['ticket_type']} → {result['queue']} ({inference_time*1000:.2f}ms)")
        
        return jsonify(result), 200
    
    except Exception as e:
        logger.error(f"Error in classify: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/webhook-zammad', methods=['POST'])
def webhook_zammad():
    """Webhook endpoint for Zammad integration"""
    try:
        data = request.get_json(force=True, silent=True)
        
        # --- DEBUGGING: Print data sebiji-sebiji kat CMD ---
        print("\n" + "="*50)
        print("📥 DATA MASUK DARI ZAMMAD:")
        print(data)
        print("="*50 + "\n")
        
        if not data:
            return jsonify({'success': False, 'error': 'No data received from Zammad'}), 400
        
        # API Key validation
        api_key = request.args.get('api_key', '')
        if api_key != API_SECRET_KEY:
            return jsonify({'success': False, 'error': 'Invalid API key'}), 401
        
        # Extract ticket information
        ticket_id = data.get('ticket', {}).get('id') or data.get('id', 'unknown')
        ticket_number = data.get('ticket', {}).get('number') or data.get('number', '')
        subject = data.get('ticket', {}).get('title') or data.get('title') or data.get('subject', '')
        
        # Extract article/body content
        article = data.get('article', {})
        if isinstance(article, list) and len(article) > 0:
            body = article[0].get('body', '')
        elif isinstance(article, dict):
            body = article.get('body') or data.get('message') or data.get('body', '')
        else:
            body = ''
            
        if not subject and not body:
            return jsonify({'success': False, 'error': 'Missing content (Subject/Body)'}), 400
            
        # Classify the ticket
        result = classifier.classify_ticket(subject, body)
        if not result['success']:
            return jsonify(result), 500
        
        # Format response for Zammad
        response = {
            'success': True,
            'ticket_id': ticket_id,
            'ticket_number': ticket_number,
            'classification': {
                'type': result['ticket_type'],
                'type_confidence': result['type_confidence'],
                'type_model': result['type_model'],
                'queue': result['queue'],
                'queue_confidence': result['queue_confidence'],
                'queue_model': result['queue_model'],
                'priority': result['priority']
            },
            'zammad_update': {
                'group': result['queue'],
                'priority': result['priority'],
                'tags': [result['ticket_type'], 'ml-classified'],
                'note': f"[ML Classification - Hybrid Approach]\n" \
                       f"Type: {result['ticket_type']} ({result['type_confidence']*100:.1f}% - {result['type_model']})\n" \
                       f"Queue: {result['queue']} ({result['queue_confidence']*100:.1f}% - {result['queue_model']})\n" \
                       f"Priority: {result['priority']}"
            },
            'timestamp': result['timestamp']
        }
        
        logger.info(f"✅ Berjaya! Tiket {ticket_id} -> {result['queue']}")
        logger.info(f"Classification result for ticket #{ticket_number}: {response}")
        
        # --- ZAMMAD AUTO-UPDATER (MAGIC FYP) ---
        ZAMMAD_URL = "http://host.docker.internal:8080"  # TUKAR PORT NI IKUT ZAMMAD KAU
        ZAMMAD_TOKEN = "jbjmxCghLp1VBzCBlUkKsWPqha544Vgsi1mivOPC-2aZl1XDLVvAKV3G9pykx2wX"
        
        headers = {
            "Authorization": f"Token token={ZAMMAD_TOKEN}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "group": result['queue'],
            "priority": result['priority'],
            "tags": "ml-classified," + result['ticket_type'],
            "article": {
                "subject": "AI Classification Result",
                "body": f"Tiket ni dah di-scan oleh AI (Hybrid System).\nType: {result['ticket_type']}\nQueue: {result['queue']}\nPriority: {result['priority']}",
                "type": "note",
                "internal": True
            }
        }
        
        try:
            update_url = f"{ZAMMAD_URL}/api/v1/tickets/{ticket_id}"
            zammad_req = requests.put(update_url, json=payload, headers=headers)
            logger.info(f"🔄 Zammad Update Status: {zammad_req.status_code}")
        except Exception as update_err:
            logger.error(f"❌ Gagal hantar update ke Zammad: {update_err}")
        # --- TAMAT MAGIC ---

        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"Error kritikal: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/stats', methods=['GET'])
def stats():
    """Get model statistics and strategy info"""
    return jsonify({
        'version': API_VERSION,
        'strategy': 'hybrid_approach',
        'models': {
            'type_classification': {
                'model': 'RoBERTa-base',
                'accuracy': '85.7%',
                'speed': '~11ms per ticket',
                'reason': 'Best accuracy for complex text understanding'
            },
            'queue_classification': {
                'model': 'Logistic Regression + TF-IDF',
                'accuracy': '60.4%',
                'speed': '~0.1ms per ticket',
                'reason': 'Better accuracy (vs RoBERTa 47.8%) + 100x faster'
            },
            'priority': {
                'model': 'Rule-based',
                'method': 'Keyword matching',
                'reason': 'Fast and interpretable'
            }
        },
        'insight': 'Empirical testing showed Basic ML outperforms RoBERTa for queue routing, demonstrating that complexity does not always equal better performance.'
    })


# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'success': False, 'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'success': False, 'error': 'Internal server error'}), 500


if __name__ == '__main__':
    logger.info("\n" + "="*80)
    logger.info("TICKET CLASSIFICATION API - VERSION 1.0")
    logger.info("HYBRID APPROACH: Best of Both Worlds")
    logger.info("="*80)
    logger.info(f"Version: {API_VERSION}")
    logger.info(f"Type Model: RoBERTa (85.7% accuracy)")
    logger.info(f"Queue Model: Basic ML (60.4% accuracy, 100x faster)")
    logger.info("="*80)
    logger.info("\nStarting server on http://0.0.0.0:5000")
    logger.info("="*80 + "\n")
    
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False
    )