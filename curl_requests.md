# Test weather (your original failing request)
curl -X POST "http://localhost:8000/weather" \
  -H "Content-Type: application/json" \
  -d '{"city": "Hyderabad"}'

# Test addition
curl -X POST "http://localhost:8000/add-simple" \
  -H "Content-Type: application/json" \
  -d '{"a": 14, "b": 23}'

# Test capitalizer
curl -X POST "http://localhost:8000/capitalize" \
  -H "Content-Type: application/json" \
  -d '{"text": "hello world"}'