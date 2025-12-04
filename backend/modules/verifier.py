import warnings
from duckduckgo_search import DDGS
import re

# Silence the library warning
warnings.filterwarnings("ignore", category=RuntimeWarning, module="duckduckgo_search")

def extract_significant_words(text):
    """
    Extracts unique words longer than 4 characters to avoid matching 
    on common words like 'the', 'has', 'news', 'update'.
    """
    # Simple cleanup
    clean_text = re.sub(r'[^\w\s]', '', text.lower())
    words = clean_text.split()
    # Filter: length > 4 and not common generic news words
    generic_news_words = {"breaking", "report", "update", "news", "today", "live", "watch"}
    significant = {w for w in words if len(w) > 4 and w not in generic_news_words}
    return significant

def verify_news_context(text: str, max_results=3):
    """
    Searches web and REJECTS results that don't share enough specific vocabulary.
    """
    # 1. Create Query from first sentence
    query_text = " ".join(text.split()[:15])
    print(f"[Verifier] Searching: '{query_text}'")
    
    # 2. Extract "Fingerprint" of the input text (first 300 chars)
    input_fingerprint = extract_significant_words(text[:300])
    
    results = []
    
    try:
        ddgs = DDGS()
        # Fetch more results (10) because we will likely reject many
        search_hits = ddgs.news(keywords=query_text, max_results=10)
        
        if search_hits:
            for r in search_hits:
                title = r.get("title", "")
                snippet = r.get("body", "")
                url = r.get("url", "")
                
                # 3. Create "Fingerprint" of the Search Result
                result_content = title + " " + snippet
                result_fingerprint = extract_significant_words(result_content)
                
                # 4. Calculate Overlap
                # Intersection of words like "sovereignty", "abolish", "currency"
                overlap = input_fingerprint.intersection(result_fingerprint)
                
                # --- THE STRICT FILTER ---
                # We require at least 3 SHARED complex words.
                # "Washington" + "Government" = 2 matches (REJECT)
                # "Washington" + "Currency" + "Bill" = 3 matches (ACCEPT)
                if len(overlap) < 3:
                    print(f"[Verifier] Skipped irrelevant result: {title} (Overlap: {len(overlap)})")
                    continue
                
                print(f"[Verifier] Verified Match: {title} (Shared: {overlap})")
                
                results.append({
                    "source": r.get("source", "Unknown"),
                    "title": title,
                    "url": url,
                    "date": r.get("date", ""),
                    "snippet": snippet
                })
                
                if len(results) >= max_results: 
                    break
                
    except Exception as e:
        print(f"[Verifier Error] {e}")
        return []

    return results

def analyze_search_results(results):
    if not results:
        return "No direct corroboration found (Topic mismatch or unique story)."
    
    sources = [r['source'] for r in results]
    return f"Corroborated by: {', '.join(sources[:3])}"