"""
AI-Powered Selenium Automation System
Handles dynamic web automation with AI-based edge case handling
"""

import os
import json
import time
import base64
import re
from io import BytesIO
from typing import Dict, List, Optional, Any
from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from dotenv import load_dotenv
import requests
from PIL import Image

# Load environment variables
load_dotenv()

# Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
USE_OLLAMA = os.getenv("USE_OLLAMA", "false").lower() == "true"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
GROQ_TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", "llama-3.3-70b-versatile")
GROQ_VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "llama-3.2-90b-vision-preview")

# Flask app
app = Flask(__name__)
CORS(app)

# Global browser instance
driver = None

# Load website patterns
def load_patterns():
    """Load or create website patterns database"""
    if os.path.exists("patterns.json"):
        with open("patterns.json", "r") as f:
            return json.load(f)
    
    default_patterns = {
        "youtube": {
            "domain": "youtube.com",
            "search_box": ["input[id='search']", "input[name='search_query']"],
            "search_button": ["button[id='search-icon-legacy']"],
            "play_video": ["video", ".html5-main-video"]
        },
        "amazon": {
            "domain": "amazon.in",
            "search_box": ["input[id='twotabsearchtextbox']"],
            "search_button": ["input[id='nav-search-submit-button']"],
            "continue_button": ["a[href*='redirect']", "button:contains('Continue')"]
        },
        "google": {
            "domain": "google.com",
            "search_box": ["textarea[name='q']", "input[name='q']"],
            "search_button": ["button[name='btnK']", "input[name='btnK']"]
        },
        "googleflights": {
            "domain": "google.com/travel/flights",
            "search_box": ["input[placeholder*='Where']", "input[aria-label*='Where']"],
            "date_picker": ["input[placeholder*='Departure']", "input[aria-label*='Departure']"]
        },
        "skyscanner": {
            "domain": "skyscanner.co.in",
            "search_box": ["input[placeholder*='From']", "input[id*='origin']"]
        },
        "makemytrip": {
            "domain": "makemytrip.com",
            "search_box": ["input[id='fromCity']", "input[placeholder*='From']"]
        },
        "cleartrip": {
            "domain": "cleartrip.com",
            "search_box": ["input[placeholder*='Where from']"]
        }
    }
    
    with open("patterns.json", "w") as f:
        json.dump(default_patterns, f, indent=2)
    
    return default_patterns

patterns = load_patterns()

class AIHelper:
    """AI Helper for text and vision tasks"""
    
    @staticmethod
    def call_groq_text(prompt: str, system_prompt: str = None) -> str:
        """Call Groq text API"""
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        data = {
            "model": GROQ_TEXT_MODEL,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 4000
        }
        
        try:
            response = requests.post(url, headers=headers, json=data, timeout=30)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"Groq API error: {e}")
            return None
    
    @staticmethod
    def call_ollama_text(prompt: str, system_prompt: str = None) -> str:
        """Call Ollama text API"""
        url = f"{OLLAMA_BASE_URL}/api/generate"
        
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        data = {
            "model": OLLAMA_MODEL,
            "prompt": full_prompt,
            "stream": False
        }
        
        try:
            response = requests.post(url, json=data, timeout=60)
            response.raise_for_status()
            return response.json()["response"]
        except Exception as e:
            print(f"Ollama API error: {e}")
            return None
    
    @staticmethod
    def call_text_ai(prompt: str, system_prompt: str = None) -> str:
        """Call text AI based on configuration"""
        if USE_OLLAMA:
            return AIHelper.call_ollama_text(prompt, system_prompt)
        else:
            return AIHelper.call_groq_text(prompt, system_prompt)
    
    @staticmethod
    def call_groq_vision(prompt: str, image_base64: str) -> str:
        """Call Groq vision API"""
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": GROQ_VISION_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            "temperature": 0.5,
            "max_tokens": 4000
        }
        
        try:
            response = requests.post(url, headers=headers, json=data, timeout=30)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"Groq Vision API error: {e}")
            return None

class BrowserAutomation:
    """Main browser automation class"""
    
    def __init__(self):
        self.driver = None
        self.wait = None
        self.ai = AIHelper()
    
    def start_browser(self):
        """Initialize browser"""
        if self.driver:
            return
        
        options = webdriver.ChromeOptions()
        options.add_argument("--start-maximized")
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option("useAutomationExtension", False)
        
        self.driver = webdriver.Chrome(options=options)
        self.wait = WebDriverWait(self.driver, 10)
        
        # Stealth mode
        self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
    
    def stop_browser(self):
        """Close browser"""
        if self.driver:
            self.driver.quit()
            self.driver = None
            self.wait = None
    
    def take_screenshot(self) -> str:
        """Take screenshot and return base64"""
        try:
            screenshot = self.driver.get_screenshot_as_png()
            img = Image.open(BytesIO(screenshot))
            
            # Resize for API efficiency
            img.thumbnail((1280, 720), Image.Resampling.LANCZOS)
            
            buffer = BytesIO()
            img.save(buffer, format="PNG")
            return base64.b64encode(buffer.getvalue()).decode()
        except Exception as e:
            print(f"Screenshot error: {e}")
            return None
    
    def detect_edge_case(self) -> Optional[Dict]:
        """Use AI vision to detect edge cases"""
        screenshot = self.take_screenshot()
        if not screenshot:
            return None
        
        prompt = """Analyze this webpage screenshot. Identify any:
1. Bot detection popups/messages
2. "Continue to..." buttons
3. CAPTCHA challenges
4. Cookie consent banners
5. Age verification prompts
6. Login/signup walls
7. Any blocking overlays

Respond in JSON format:
{
    "edge_case_detected": true/false,
    "type": "bot_detection|captcha|cookie_consent|login_wall|other",
    "description": "brief description",
    "suggested_action": "click_continue|accept_cookies|close_popup|manual_intervention",
    "selector_hints": ["possible CSS selectors to try"]
}"""
        
        response = self.ai.call_groq_vision(prompt, screenshot)
        if not response:
            return None
        
        try:
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
        
        return None
    
    def handle_edge_case(self, edge_case: Dict) -> bool:
        """Handle detected edge case"""
        if not edge_case.get("edge_case_detected"):
            return False
        
        print(f"Handling edge case: {edge_case.get('type')}")
        
        selectors = edge_case.get("selector_hints", [])
        action = edge_case.get("suggested_action", "")
        
        # Try suggested selectors
        for selector in selectors:
            try:
                element = self.driver.find_element(By.CSS_SELECTOR, selector)
                if element.is_displayed():
                    element.click()
                    time.sleep(2)
                    return True
            except:
                continue
        
        # Fallback: try common patterns
        common_selectors = [
            "button:contains('Continue')",
            "a:contains('Continue')",
            "button[id*='continue']",
            "button[id*='accept']",
            "button.accept",
            "#accept",
            ".cookie-accept",
            "[data-action='accept']"
        ]
        
        for selector in common_selectors:
            try:
                # Convert jQuery-style selectors to XPath for :contains
                if ":contains" in selector:
                    text = selector.split(":contains('")[1].split("')")[0]
                    tag = selector.split(":contains")[0]
                    xpath = f"//{tag}[contains(text(), '{text}')]"
                    element = self.driver.find_element(By.XPATH, xpath)
                else:
                    element = self.driver.find_element(By.CSS_SELECTOR, selector)
                
                if element.is_displayed():
                    element.click()
                    time.sleep(2)
                    return True
            except:
                continue
        
        return False
    
    def find_element_smart(self, selectors: List[str]):
        """Try multiple selectors and use AI if all fail"""
        for selector in selectors:
            try:
                element = self.wait.until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, selector))
                )
                return element
            except:
                continue
        
        # AI fallback
        screenshot = self.take_screenshot()
        if screenshot:
            prompt = f"""Find the element matching these selectors: {selectors}
Look at the screenshot and provide the best CSS selector or XPath.
Respond with just the selector, nothing else."""
            
            response = self.ai.call_groq_vision(prompt, screenshot)
            if response:
                try:
                    suggested_selector = response.strip().strip('"\'')
                    return self.driver.find_element(By.CSS_SELECTOR, suggested_selector)
                except:
                    pass
        
        return None
    
    def parse_command(self, command: str) -> Dict:
        """Use AI to parse natural language command"""
        system_prompt = """You are a web automation parser. Convert natural language commands into structured actions.
Respond ONLY with valid JSON, no markdown, no explanation and no preamble or Meta-commentary.

Format:
{
    "action": "search|navigate|click|type|play_video|extract_data|research_and_recommend|search_flights",
    "website": "youtube|amazon|google|googleflights|skyscanner|makemytrip|cleartrip|website_name",
    "target": "what to search/click/type",
    "url": "full URL if navigate action",
    "additional_params": {
        "from": "origin city/airport",
        "to": "destination city/airport", 
        "date": "departure date if mentioned",
        "return_date": "return date if mentioned"
    }
}

Use "research_and_recommend" action when user asks for "best", "top", "find me", "recommend", "which one should I buy", etc.
Use "search_flights" action when user asks about flights, tickets, travel between cities.
For flight searches, automatically select "googleflights" as the website unless user specifies another.
Respond ONLY with valid JSON, no markdown, no language specifier, no explanation, no fenced code block, and no preamble or Meta-commentary."""
        
        response = self.ai.call_text_ai(command, system_prompt)
        if not response:
            return {"action": "unknown", "website": "other"}
        
        try:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
        
        return {"action": "unknown", "website": "other"}
    
    def execute_command(self, command: str) -> Dict:
        """Execute automation command"""
        try:
            # Parse command
            parsed = self.parse_command(command)
            action = parsed.get("action")
            website = parsed.get("website", "other")
            target = parsed.get("target", "")
            url = parsed.get("url")
            
            print(f"Parsed: {parsed}")
            
            # Navigate to website
            if action == "navigate" and url:
                self.driver.get(url)
            elif website in patterns:
                domain = patterns[website]["domain"]
                self.driver.get(f"https://{domain}")
            elif url:
                self.driver.get(url)
            # else:
            #     return {"success": False, "message": "No URL specified"}
            
            time.sleep(2)
            
            # Check for edge cases
            edge_case = self.detect_edge_case()
            if edge_case and edge_case.get("edge_case_detected"):
                self.handle_edge_case(edge_case)
                time.sleep(2)
            
            # Execute action
            if action == "search":
                return self.perform_search(website, target)
            elif action == "play_video":
                return self.play_youtube_video(target)
            elif action == "research_and_recommend":
                return self.research_and_recommend(website, target)
            elif action == "search_flights":
                return self.search_flights(website, parsed)
            elif action == "click":
                return self.perform_click(target)
            elif action == "type":
                return self.perform_type(target)
            elif action == "extract_data":
                return self.extract_data(target)
            elif action == "navigate":
                return {"success": True, "message": f"Navigated to {self.driver.current_url}"}
            else:
                return {"success": False, "message": f"Unknown action: {action}"}
        
        except Exception as e:
            return {"success": False, "message": str(e)}
    
    def perform_search(self, website: str, query: str) -> Dict:
        """Perform search on website"""
        try:
            if website not in patterns:
                return {"success": False, "message": f"No patterns for {website}"}
            
            # Find search box
            search_box = self.find_element_smart(patterns[website]["search_box"])
            if not search_box:
                return {"success": False, "message": "Could not find search box"}
            
            search_box.clear()
            search_box.send_keys(query)
            search_box.send_keys(Keys.RETURN)
            
            time.sleep(3)
            
            # Check for edge cases after search
            edge_case = self.detect_edge_case()
            if edge_case and edge_case.get("edge_case_detected"):
                self.handle_edge_case(edge_case)
            
            return {
                "success": True,
                "message": f"Searched for '{query}' on {website}",
                "url": self.driver.current_url
            }
        
        except Exception as e:
            return {"success": False, "message": str(e)}
    
    def play_youtube_video(self, query: str) -> Dict:
        """Search and play YouTube video"""
        try:
            result = self.perform_search("youtube", query)
            if not result["success"]:
                return result
            
            time.sleep(2)
            
            # Click first video
            try:
                video = self.wait.until(
                    EC.element_to_be_clickable((By.CSS_SELECTOR, "a#video-title"))
                )
                video.click()
                
                time.sleep(3)
                
                return {
                    "success": True,
                    "message": f"Playing video for '{query}'",
                    "url": self.driver.current_url
                }
            except:
                return {"success": False, "message": "Could not find video to play"}
        
        except Exception as e:
            return {"success": False, "message": str(e)}
    
    def perform_click(self, target: str) -> Dict:
        """Click element based on description"""
        screenshot = self.take_screenshot()
        if not screenshot:
            return {"success": False, "message": "Could not take screenshot"}
        
        prompt = f"""Find and provide the CSS selector or XPath for: {target}
Respond with ONLY the selector, nothing else."""
        
        response = self.ai.call_groq_vision(prompt, screenshot)
        if not response:
            return {"success": False, "message": "AI could not find element"}
        
        try:
            selector = response.strip().strip('"\'')
            element = self.driver.find_element(By.CSS_SELECTOR, selector)
            element.click()
            return {"success": True, "message": f"Clicked on {target}"}
        except:
            return {"success": False, "message": f"Could not click {target}"}
    
    def perform_type(self, text: str) -> Dict:
        """Type text into focused element"""
        try:
            active = self.driver.switch_to.active_element
            active.send_keys(text)
            return {"success": True, "message": f"Typed: {text}"}
        except Exception as e:
            return {"success": False, "message": str(e)}
    
    def extract_data(self, target: str) -> Dict:
        """Extract data from page"""
        screenshot = self.take_screenshot()
        if not screenshot:
            return {"success": False, "message": "Could not take screenshot"}
        
        prompt = f"""Extract the following data from this webpage: {target}
Provide the data in a structured format."""
        
        response = self.ai.call_groq_vision(prompt, screenshot)
        if not response:
            return {"success": False, "message": "AI could not extract data"}
        
        return {
            "success": True,
            "message": "Data extracted",
            "data": response
        }
    
    def research_and_recommend(self, website: str, query: str) -> Dict:
        """Research products/items and provide recommendation"""
        try:
            # First perform the search
            search_result = self.perform_search(website, query)
            if not search_result["success"]:
                return search_result
            
            time.sleep(3)
            
            # Scroll and collect multiple screenshots to see more products
            screenshots = []
            products_data = []
            
            print("📸 Collecting product information...")
            
            # Take initial screenshot
            screenshot = self.take_screenshot()
            if screenshot:
                screenshots.append(screenshot)
            
            # Scroll down to load more products (3 scrolls)
            for i in range(3):
                self.driver.execute_script("window.scrollBy(0, 800);")
                time.sleep(2)
                screenshot = self.take_screenshot()
                if screenshot:
                    screenshots.append(screenshot)
            
            # Analyze each screenshot to extract product information
            for idx, screenshot in enumerate(screenshots):
                print(f"🔍 Analyzing section {idx + 1}/{len(screenshots)}...")
                
                extract_prompt = """Analyze this product listing page and extract ALL visible products.
For each product provide:
- Product name
- Price (in numbers only)
- Key specifications (RAM, Storage, Processor, Graphics card if visible)
- Rating (if visible)
- Any badges/labels (bestseller, amazon's choice, etc.)

Format as JSON array:
[
    {
        "name": "product name",
        "price": 65999,
        "specs": {"ram": "16GB", "storage": "512GB SSD", "processor": "Intel i7", "gpu": "RTX 3050"},
        "rating": 4.5,
        "badges": ["Amazon's Choice"]
    }
]

Return ONLY the JSON array, nothing else."""
                
                response = self.ai.call_groq_vision(extract_prompt, screenshot)
                if response:
                    try:
                        # Extract JSON from response
                        json_match = re.search(r'\[.*\]', response, re.DOTALL)
                        if json_match:
                            products = json.loads(json_match.group())
                            products_data.extend(products)
                    except Exception as e:
                        print(f"Error parsing products from section {idx + 1}: {e}")
            
            if not products_data:
                return {
                    "success": False,
                    "message": "Could not extract product information"
                }
            
            print(f"✅ Found {len(products_data)} products")
            
            # Remove duplicates based on name similarity
            unique_products = []
            seen_names = set()
            for product in products_data:
                name_key = product.get("name", "").lower()[:50]  # First 50 chars
                if name_key and name_key not in seen_names:
                    seen_names.add(name_key)
                    unique_products.append(product)
            
            print(f"📊 Analyzing {len(unique_products)} unique products...")
            
            # Now ask AI to analyze and recommend
            analysis_prompt = f"""You are a product research expert. Analyze these products and provide a detailed recommendation.

User Query: {query}

Products Found:
{json.dumps(unique_products, indent=2)}

Provide a comprehensive analysis of upto 5 products in JSON format:
{{
    "top_recommendation": {{
        "product_name": "exact name",
        "price": price,
        "reason": "detailed explanation why this is the best choice"
    }},
    "runner_up": {{
        "product_name": "exact name",
        "price": price,
        "reason": "why this is second best"
    }},
    "budget_option": {{
        "product_name": "exact name",
        "price": price,
        "reason": "best value for money"
    }},
    "analysis": {{
        "total_products_analyzed": count,
        "price_range": "min - max",
        "key_findings": ["finding 1", "finding 2"],
        "buying_advice": "general advice for this category"
    }},
    "all_products_ranked": [
        {{"name": "...", "price": ..., "score": 9.5, "pros": ["..."], "cons": ["..."]}},
        ...
    ]
}}

Be thorough, compare specs, value for money, and user ratings."""
            
            recommendation = self.ai.call_text_ai(analysis_prompt)
            if not recommendation:
                return {
                    "success": False,
                    "message": "AI could not analyze products"
                }
            
            # Parse the recommendation
            try:
                json_match = re.search(r'\{.*\}', recommendation, re.DOTALL)
                if json_match:
                    analysis = json.loads(json_match.group())
                    
                    return {
                        "success": True,
                        "message": "Research complete",
                        "recommendation": analysis,
                        "products_found": len(unique_products),
                        "search_url": self.driver.current_url
                    }
            except:
                pass
            
            # Fallback: return raw analysis
            return {
                "success": True,
                "message": "Research complete",
                "recommendation": recommendation,
                "products_found": len(unique_products),
                "search_url": self.driver.current_url
            }
        
        except Exception as e:
            return {
                "success": False,
                "message": f"Research failed: {str(e)}"
            }
    
    def search_flights(self, website: str, parsed_command: Dict) -> Dict:
        """Search for flights and find cheapest option"""
        try:
            params = parsed_command.get("additional_params", {})
            origin = params.get("from", "")
            destination = params.get("to", "")
            
            if not origin or not destination:
                # Try to extract from target
                target = parsed_command.get("target", "")
                # Use AI to extract cities
                extract_prompt = f"""Extract origin and destination from: "{target}"
Respond ONLY with JSON: {{"from": "city/airport code", "to": "city/airport code"}}"""
                
                response = self.ai.call_text_ai(extract_prompt)
                if response:
                    try:
                        json_match = re.search(r'\{.*\}', response, re.DOTALL)
                        if json_match:
                            extracted = json.loads(json_match.group())
                            origin = extracted.get("from", origin)
                            destination = extracted.get("to", destination)
                    except:
                        pass
            
            if not origin or not destination:
                return {"success": False, "message": "Could not determine origin and destination"}
            
            # Default to Google Flights
            if website == "other" or website not in patterns:
                website = "googleflights"
            
            print(f"✈️ Searching flights from {origin} to {destination} on {website}")
            
            # Navigate to flight search website
            if website == "googleflights":
                # Build Google Flights URL
                origin_clean = origin.upper().replace(" ", "")[:3]  # Airport code
                dest_clean = destination.upper().replace(" ", "")[:3]
                url = f"https://www.google.com/travel/flights?q=flights%20from%20{origin}%20to%20{destination}"
                self.driver.get(url)
            elif website in patterns:
                domain = patterns[website]["domain"]
                self.driver.get(f"https://{domain}")
            else:
                return {"success": False, "message": f"Unknown flight website: {website}"}
            
            time.sleep(5)  # Wait for page load
            
            # Handle edge cases
            edge_case = self.detect_edge_case()
            if edge_case and edge_case.get("edge_case_detected"):
                self.handle_edge_case(edge_case)
                time.sleep(2)
            
            # For Google Flights, it auto-searches, so just wait and analyze
            if website == "googleflights":
                print("⏳ Waiting for flight results to load...")
                time.sleep(8)  # Extra time for flights to load
                
                # Scroll to see more results
                self.driver.execute_script("window.scrollBy(0, 500);")
                time.sleep(2)
            
            # Take screenshots to capture flight results
            screenshots = []
            print("📸 Capturing flight results...")
            
            screenshot = self.take_screenshot()
            if screenshot:
                screenshots.append(screenshot)
            
            # Scroll to see more flights
            for i in range(2):
                self.driver.execute_script("window.scrollBy(0, 600);")
                time.sleep(2)
                screenshot = self.take_screenshot()
                if screenshot:
                    screenshots.append(screenshot)
            
            # Extract flight data from screenshots
            all_flights = []
            for idx, screenshot in enumerate(screenshots):
                print(f"🔍 Analyzing flight section {idx + 1}/{len(screenshots)}...")
                
                extract_prompt = """Analyze this flight search results page and extract ALL visible flight options.
For each flight provide:
- Airline name
- Departure time
- Arrival time
- Duration
- Number of stops (nonstop, 1 stop, etc.)
- Price (extract ONLY the number)
- Any additional info (baggage, amenities)

Format as JSON array:
[
    {
        "airline": "Qatar Airways",
        "departure": "10:30 AM",
        "arrival": "12:45 PM", 
        "duration": "2h 15m",
        "stops": "nonstop",
        "price": 25499,
        "additional_info": "Checked bag included"
    }
]

Return ONLY the JSON array. If no flights visible, return empty array []."""
                
                response = self.ai.call_groq_vision(extract_prompt, screenshot)
                if response:
                    try:
                        json_match = re.search(r'\[.*\]', response, re.DOTALL)
                        if json_match:
                            flights = json.loads(json_match.group())
                            all_flights.extend(flights)
                    except Exception as e:
                        print(f"Error parsing flights from section {idx + 1}: {e}")
            
            if not all_flights:
                return {
                    "success": False,
                    "message": "Could not extract flight information. Page may still be loading or format changed."
                }
            
            print(f"✅ Found {len(all_flights)} flights")
            
            # Remove duplicates
            unique_flights = []
            seen_flights = set()
            for flight in all_flights:
                flight_key = f"{flight.get('airline', '')}_{flight.get('departure', '')}_{flight.get('price', 0)}"
                if flight_key not in seen_flights:
                    seen_flights.add(flight_key)
                    unique_flights.append(flight)
            
            # Find cheapest
            cheapest = min(unique_flights, key=lambda x: x.get("price", float('inf')))
            
            # Get AI analysis
            analysis_prompt = f"""Analyze these flight options from {origin} to {destination}:

{json.dumps(unique_flights, indent=2)}

Provide a detailed analysis in JSON format:
{{
    "cheapest_flight": {{
        "airline": "...",
        "price": ...,
        "departure": "...",
        "arrival": "...",
        "duration": "...",
        "stops": "...",
        "why_recommended": "explanation"
    }},
    "best_value": {{
        "airline": "...",
        "price": ...,
        "why_recommended": "best balance of price and convenience"
    }},
    "fastest_option": {{
        "airline": "...",
        "duration": "...",
        "price": ...,
        "why_recommended": "quickest travel time"
    }},
    "analysis": {{
        "total_flights_found": count,
        "price_range": "min - max",
        "average_price": average,
        "recommendations": ["tip 1", "tip 2"],
        "best_time_to_book": "advice"
    }}
}}"""
            
            recommendation = self.ai.call_text_ai(analysis_prompt)
            if recommendation:
                try:
                    json_match = re.search(r'\{.*\}', recommendation, re.DOTALL)
                    if json_match:
                        analysis = json.loads(json_match.group())
                        
                        return {
                            "success": True,
                            "message": f"Found {len(unique_flights)} flights from {origin} to {destination}",
                            "cheapest_flight": cheapest,
                            "all_flights": unique_flights,
                            "analysis": analysis,
                            "search_url": self.driver.current_url
                        }
                except:
                    pass
            
            # Fallback response
            return {
                "success": True,
                "message": f"Found {len(unique_flights)} flights",
                "cheapest_flight": cheapest,
                "all_flights": unique_flights,
                "search_url": self.driver.current_url
            }
        
        except Exception as e:
            return {
                "success": False,
                "message": f"Flight search failed: {str(e)}"
            }

# Global automation instance
automation = BrowserAutomation()

@app.route("/")
def index():
    #server /frontend/index.html
    return send_from_directory("frontend", "index.html")

# API Routes
@app.route("/start", methods=["POST"])
def start_browser():
    """Start browser session"""
    try:
        automation.start_browser()
        return jsonify({"success": True, "message": "Browser started"})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/stop", methods=["POST"])
def stop_browser():
    """Stop browser session"""
    try:
        automation.stop_browser()
        return jsonify({"success": True, "message": "Browser stopped"})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/command", methods=["POST"])
def execute_command():
    """Execute automation command"""
    try:
        data = request.json
        command = data.get("command") or data.get("instruction")
        
        if not command:
            return jsonify({"success": False, "message": "No command provided"}), 400
        
        if not automation.driver:
            automation.start_browser()
        
        result = automation.execute_command(command)
        response = jsonify(result)
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'POST, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
        return response

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/screenshot", methods=["GET"])
def get_screenshot():
    """Get current screenshot"""
    try:
        if not automation.driver:
            return jsonify({"success": False, "message": "Browser not started"}), 400
        
        screenshot = automation.take_screenshot()
        if screenshot:
            return jsonify({"success": True, "screenshot": screenshot})
        else:
            return jsonify({"success": False, "message": "Could not capture screenshot"}), 500
    
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/status", methods=["GET"])
def get_status():
    """Get automation status"""
    return jsonify({
        "browser_active": automation.driver is not None,
        "current_url": automation.driver.current_url if automation.driver else None,
        "ai_provider": "ollama" if USE_OLLAMA else "groq"
    })

if __name__ == "__main__":
    print("🚀 AI-Powered Selenium Automation System")
    print(f"AI Provider: {'Ollama' if USE_OLLAMA else 'Groq'}")
    print("Starting Flask server...")
    app.run(host="0.0.0.0", port=5000, debug=True)