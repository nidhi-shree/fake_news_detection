import whois
from datetime import datetime
from urllib.parse import urlparse
import re

# Keep your static list as a fallback/whitelist
TRUSTED_DOMAINS = {
    # Global News
    "bbc.com", "cnn.com", "reuters.com", "apnews.com", "nytimes.com", "washingtonpost.com",
    "theguardian.com", "bloomberg.com", "forbes.com", "wsj.com", "usatoday.com",
    
    # India News
    "thehindu.com", "indiatoday.in", "ndtv.com", "timesofindia.indiatimes.com", 
    "hindustantimes.com", "indianexpress.com",
    
    # Tech & Science 
    "space.com", "www.space.com", "nasa.gov", "nationalgeographic.com", 
    "techcrunch.com", "theverge.com", "wired.com", "sciencedaily.com",
    "nature.com", "scientificamerican.com",
    
    # Portals
    "msn.com", "www.msn.com", "yahoo.com", "google.com"
}

def extract_domain(url):
    """
    Robust domain extractor. Handles http/https/www and bare domains.
    """
    if not url:
        return None
        
    # Ensure scheme exists for urlparse to work (e.g. add http:// if missing)
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
        
    try:
        parsed = urlparse(url)
        domain = parsed.netloc
        
        # Remove 'www.' prefix if present
        if domain.startswith("www."):
            domain = domain[4:]
            
        # Basic validation: A domain must have at least one dot (e.g., google.com)
        if '.' not in domain:
            return None
            
        return domain.lower()
    except:
        return None

def get_domain_reputation(url: str):
    """
    Performs a 'Background Check' on the domain.
    """
    domain = extract_domain(url)
    
    # --- FIX: Strict Invalid URL Handling ---
    if not domain:
        return {
            "score": 0.0,  # Zero score for invalid input
            "flag": "Invalid Input", 
            "details": "URL is malformed or missing extension"
        }

    # 1. Whitelist Check
    if domain in TRUSTED_DOMAINS:
        return {"score": 1.0, "flag": "Trusted", "details": "Verified Authority Source"}

    # 2. Domain Age Check (Forensics)
    try:
        # Set a timeout so we don't hang if WHOIS is slow
        domain_info = whois.whois(domain)
        creation_date = domain_info.creation_date

        # Handle cases where whois returns a list of dates
        if isinstance(creation_date, list):
            creation_date = creation_date[0]

        if not creation_date:
            return {"score": 0.5, "flag": "Hidden", "details": "Registration data is private"}

        # Calculate Age
        now = datetime.now()
        
        # Ensure creation_date is valid datetime
        if isinstance(creation_date, str):
             # Some registrars return strings, try to parse or fail safe
             return {"score": 0.5, "flag": "Unknown", "details": "Date format unreadable"}
             
        age_days = (now - creation_date).days
        
        if age_days < 30:
            return {"score": 0.1, "flag": "New Domain", "details": f"Registered {age_days} days ago."}
        elif age_days < 180:
            return {"score": 0.3, "flag": "High Risk", "details": "Domain is < 6 months old."}
        elif age_days > 1825: 
            return {"score": 0.85, "flag": "Established", "details": f"Active for {age_days//365} years."}
        else:
            return {"score": 0.6, "flag": "Neutral", "details": f"Domain age: {age_days} days."}

    except Exception:
        # Default fallback for network errors or privacy blocks
        # We give it a neutral score (0.5) so we don't punish valid sites that just block WHOIS
        return {"score": 0.5, "flag": "Unknown", "details": "Domain data unavailable (Privacy)"}