import requests

url = "https://cricbuzz-cricket.p.rapidapi.com/mcenter/v1/40381/hscard"

headers = {
    "x-rapidapi-key": "7a5d8fbee5mshdccff0eadf31a2ap11f119jsnbe7d636d72ae",
    "x-rapidapi-host": "cricbuzz-cricket.p.rapidapi.com"
}

resp = requests.get(url, headers=headers)
print("Status:", resp.status_code)
print("Text:", resp.text[:200])
