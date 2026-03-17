# 🤖 Zammad AI Ticket Classifier (RoBERTa-ML)

> **⚠️ Project Status: Under Development (Beta)** > This project is currently in the **Testing & Debugging Phase**. While the core AI logic is functional, there is a known integration issue (HTTP 422) being resolved regarding the data return from the API to Zammad.

An automated helpdesk ticket classification system that integrates **Zammad** with an **NLP API** powered by the **RoBERTa** model. This system intercepts incoming support emails, analyzes the content via deep learning, and automatically assigns the correct **Group** and **Priority**.

---

## 🏗️ System Architecture
1. **Email Client (Gmail):** Acts as the primary source for incoming support tickets.
2. **Zammad Helpdesk:** The core ticketing system for managing agent workflows.
3. **AI Classifier API (Flask):** The "brain" of the system using a RoBERTa-based deep learning model.
4. **Webhook Integration:** Bridges Zammad and the AI API for real-time ticket triage.

---

## 📁 Project Structure
- `zammad/`: Contains Docker Compose configurations for the Zammad stack (PostgreSQL, Elasticsearch, Redis).
- `ticket_classifier_api/`: Python source code for the AI API, Dockerfile, and NLP processing scripts.

---

## 🚀 Getting Started

### 1. Prerequisites
- **Docker & Docker Compose** installed.
- **Python 3.10+** (if running outside Docker).

### 2. Setup AI Model Weights (Mandatory)
Due to GitHub's file size limitations, the pre-trained model weights (>800MB) are **not** included in this repository.
1. Download the `models` folder from: **[I will update later*]**
2. Extract the contents into the `ticket_classifier_api/models/` directory.
3. Ensure the structure is: `ticket_classifier_api/models/roberta/...`

### 3. Deployment
Run the following commands to spin up the microservices:

```bash
# Start the Zammad Ticketing System
cd zammad
docker-compose up -d

# Start the AI Classifier API
cd ../ticket_classifier_api
docker-compose up --build -d
