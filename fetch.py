from dotenv import load_dotenv
import os
import requests

load_dotenv()

Groq_api_key = os.getenv("GROQ_API_KEY")
app_id = os.getenv("ADZUNA_APP_ID")
app_key = os.getenv("ADZUNA_APP_KEY")

response  = requests.get("https://api.adzuna.com/v1/api/jobs/in/search/1",
                         params={"app_id":app_id, "app_key":app_key, "what":"data analyst", "where":"Bangalore", "results_per_page":20},
                         timeout=15)
response.raise_for_status()

data = response.json()

print(data.get("count"))

for job in data.get("results", []):
    print(job.get("title"))
    print(job.get("company", {}).get("display_name"))
    print(job.get("location", {}).get("display_name"))
    print(job.get("salary_min"))
    print("**********************")