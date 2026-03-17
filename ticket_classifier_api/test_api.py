import requests
import json

print("Testing Ticket Classification API\n" + "="*60)

import requests
response = requests.get('http://localhost:5000/health')
print(response.json())

# Test 1: Health check
print("\n[TEST 1] Health Check...")
response = requests.get('http://localhost:5000/health')
print(json.dumps(response.json(), indent=2))

# Test 2: Classify a ticket
print("\n[TEST 2] Classify Ticket...")
response = requests.post(
    'http://localhost:5000/api/classify',
    json={
        'subject': 'Software integration errors',
        'body': 'support required for data analytics issues a financial firm is encountering discrepancies in data analytics and needs assistance with investment optimization which appears to be due to software integration errors'
    }
)

result = response.json()
print(json.dumps(result, indent=2))

if result['success']:
    print(f"\n✅ Classification successful!")
    print(f"   Type: {result['ticket_type']} (Model: {result['type_model']})")
    print(f"   Queue: {result['queue']} (Model: {result['queue_model']})")
    print(f"   Priority: {result['priority']}")
    print(f"   Time: {result['inference_time_ms']}ms")
else:
    print(f"\n❌ Classification failed: {result.get('error')}")

print("\n" + "="*60)