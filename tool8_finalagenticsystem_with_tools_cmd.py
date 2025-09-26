# pip install accelerate transformers colorama requests beautifulsoup4 PyPDF2 chromadb sentence-transformers langchain numpy pandas sec-api pytickertick

import json
import re
import os
import requests
import time
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import textwrap
from colorama import init, Fore, Back, Style
import pandas as pd
from bs4 import BeautifulSoup
import PyPDF2
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
import numpy as np
import tickertick as tt
import tickertick.query as query

# Initialize colorama for colored output
init(autoreset=True)

# Login to Hugging Face
login(token='')

# ===========================
# TOOL IMPLEMENTATIONS
# ===========================

class SECEdgarTool:
    """Tool for downloading 10-K filings from SEC EDGAR"""
    
    def __init__(self, email: str = "research@example.com", output_dir: str = "sec_filings"):
        self.email = email
        self.output_dir = output_dir
        self.base_url = "https://data.sec.gov"
        self.archives_url = "https://www.sec.gov/Archives/edgar/data"
        self.headers = {
            'User-Agent': f'{email} Python SEC Downloader',
            'Accept': 'application/json',
            'Host': 'data.sec.gov'
        }
        self.rate_limit_delay = 0.1
        
    def get_company_tickers(self) -> Dict:
        """Get mapping of tickers to CIKs"""
        url = "https://www.sec.gov/files/company_tickers.json"
        response = requests.get(url, headers={'User-Agent': self.headers['User-Agent']})
        return response.json()
    
    def get_cik_from_ticker(self, ticker: str) -> str:
        """Convert ticker symbol to CIK"""
        tickers = self.get_company_tickers()
        ticker = ticker.upper()
        
        for company in tickers.values():
            if company['ticker'] == ticker:
                return str(company['cik_str']).zfill(10)
        
        raise ValueError(f"Ticker {ticker} not found")
    
    def get_company_filings(self, cik: str) -> Dict:
        """Get all filings for a company"""
        url = f"{self.base_url}/submissions/CIK{cik}.json"
        time.sleep(self.rate_limit_delay)
        
        response = requests.get(url, headers=self.headers)
        response.raise_for_status()
        
        return response.json()
    
    def get_10k_filings(self, cik: str, num_filings: int = 3) -> List[Dict]:
        """Get recent 10-K filings for a company"""
        data = self.get_company_filings(cik)
        recent_filings = data['filings']['recent']
        
        df = pd.DataFrame(recent_filings)
        mask = df['form'].isin(['10-K', '10-K/A'])
        tenk_filings = df[mask].head(num_filings)
        
        filings = []
        for idx, row in tenk_filings.iterrows():
            filing = {
                'form': row['form'],
                'filing_date': row['filingDate'],
                'accession_number': row['accessionNumber'],
                'primary_document': row['primaryDocument'],
                'report_date': row.get('reportDate', ''),
            }
            
            accession_no_raw = row['accessionNumber'].replace('-', '')
            filing['document_url'] = (
                f"{self.archives_url}/{cik}/{accession_no_raw}/"
                f"{row['primaryDocument']}"
            )
            
            filings.append(filing)
        
        return filings
    
    def download_and_extract_10k(self, ticker: str, num_filings: int = 1) -> List[Dict[str, str]]:
        """Download and extract text from 10-K filings"""
        print(f"{Fore.CYAN}  [SEC Tool] Fetching 10-K filings for {ticker}...{Style.RESET_ALL}")
        
        try:
            cik = self.get_cik_from_ticker(ticker)
            filings = self.get_10k_filings(cik, num_filings)
            
            results = []
            for filing in filings:
                print(f"{Fore.CYAN}  [SEC Tool] Downloading {filing['form']} from {filing['filing_date']}...{Style.RESET_ALL}")
                
                time.sleep(self.rate_limit_delay)
                headers = self.headers.copy()
                headers['Host'] = 'www.sec.gov'
                
                response = requests.get(filing['document_url'], headers=headers)
                response.raise_for_status()
                
                # Extract text from HTML
                soup = BeautifulSoup(response.content, 'html.parser')
                text = soup.get_text()
                
                # Clean and truncate text
                text = ' '.join(text.split())
                text = text[:50000]  # Limit to first 50k characters
                
                results.append({
                    'ticker': ticker,
                    'form': filing['form'],
                    'filing_date': filing['filing_date'],
                    'text': text,
                    'url': filing['document_url']
                })
                
                print(f"{Fore.GREEN}  [SEC Tool] ✓ Successfully extracted {len(text)} characters{Style.RESET_ALL}")
            
            return results
            
        except Exception as e:
            print(f"{Fore.RED}  [SEC Tool] Error: {e}{Style.RESET_ALL}")
            return []


class NewsExtractionTool:
    """Tool for extracting news from Google"""
    
    def search_company_news(self, company_name: str, ticker: str = None) -> List[Dict]:
        """Search for company-specific news"""
        # Build search query
        query = f"{company_name}"
        if ticker:
            query += f" {ticker} stock"
        query += " news financial"
        
        print(f"{Fore.CYAN}  [News Tool] Searching news for: {query}{Style.RESET_ALL}")
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/101.0.4951.54 Safari/537.36"
        }
        
        # Encode query for URL
        encoded_query = requests.utils.quote(query)
        url = f"https://www.google.com/search?q={encoded_query}&gl=us&tbm=nws&num=20"
        
        try:
            response = requests.get(url, headers=headers)
            soup = BeautifulSoup(response.content, "html.parser")
            news_results = []

            for el in soup.select("div.SoaBEf"):
                try:
                    news_item = {
                        "link": el.find("a")["href"],
                        "title": el.select_one("div.MBeuO").get_text() if el.select_one("div.MBeuO") else "",
                        "snippet": el.select_one(".GI74Re").get_text() if el.select_one(".GI74Re") else "",
                        "date": el.select_one(".LfVVr").get_text() if el.select_one(".LfVVr") else "",
                        "source": el.select_one(".NUnG9d span").get_text() if el.select_one(".NUnG9d span") else ""
                    }
                    if news_item["title"]:  # Only add if title exists
                        news_results.append(news_item)
                except Exception as e:
                    continue

            print(f"{Fore.GREEN}  [News Tool] ✓ Found {len(news_results)} news articles{Style.RESET_ALL}")
            return news_results
            
        except Exception as e:
            print(f"{Fore.RED}  [News Tool] Error: {e}{Style.RESET_ALL}")
            return []
    
    def analyze_sentiment(self, news_items: List[Dict]) -> Dict:
        """Simple sentiment analysis based on keywords"""
        positive_keywords = ['growth', 'profit', 'success', 'increase', 'gain', 'improve', 'positive', 'record', 'strong', 'beat']
        negative_keywords = ['loss', 'decline', 'fall', 'decrease', 'negative', 'concern', 'risk', 'warning', 'weak', 'miss']
        
        sentiment_scores = []
        
        for item in news_items:
            text = (item.get('title', '') + ' ' + item.get('snippet', '')).lower()
            
            pos_count = sum(1 for word in positive_keywords if word in text)
            neg_count = sum(1 for word in negative_keywords if word in text)
            
            if pos_count > neg_count:
                sentiment = 'positive'
                score = pos_count / (pos_count + neg_count) if (pos_count + neg_count) > 0 else 0.5
            elif neg_count > pos_count:
                sentiment = 'negative'
                score = -neg_count / (pos_count + neg_count) if (pos_count + neg_count) > 0 else -0.5
            else:
                sentiment = 'neutral'
                score = 0
            
            sentiment_scores.append({
                'title': item.get('title', ''),
                'sentiment': sentiment,
                'score': score
            })
        
        # Calculate overall sentiment
        avg_score = np.mean([s['score'] for s in sentiment_scores]) if sentiment_scores else 0
        
        return {
            'overall_sentiment': 'positive' if avg_score > 0.1 else 'negative' if avg_score < -0.1 else 'neutral',
            'average_score': avg_score,
            'individual_sentiments': sentiment_scores
        }


class ChromaDBMemoryTool:
    """Tool for storing and retrieving information using ChromaDB"""
    
    def __init__(self, collection_name: str = "financial_research_memory", persist_dir: str = "./financial_memory_db"):
        self.collection_name = collection_name
        self.persist_dir = persist_dir
        
        print(f"{Fore.CYAN}  [Memory Tool] Initializing ChromaDB...{Style.RESET_ALL}")
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        
        try:
            self.collection = self.chroma_client.get_collection(name=collection_name)
            print(f"{Fore.GREEN}  [Memory Tool] ✓ Loaded existing collection{Style.RESET_ALL}")
        except:
            self.collection = self.chroma_client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"{Fore.GREEN}  [Memory Tool] ✓ Created new collection{Style.RESET_ALL}")
        
        # Text splitter for chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
    
    def store_research(self, content: str, metadata: Dict) -> bool:
        """Store research findings in memory"""
        print(f"{Fore.CYAN}  [Memory Tool] Storing research in memory...{Style.RESET_ALL}")
        
        try:
            # Create chunks
            chunks = self.text_splitter.split_text(content)
            
            # Generate embeddings
            embeddings = self.embedding_model.encode(chunks)
            
            # Prepare for storage
            ids = []
            metadatas = []
            
            timestamp = datetime.now().isoformat()
            for i, chunk in enumerate(chunks):
                chunk_id = f"{metadata.get('agent', 'unknown')}_{timestamp}_{i}"
                ids.append(chunk_id)
                
                chunk_metadata = metadata.copy()
                chunk_metadata['chunk_index'] = i
                chunk_metadata['timestamp'] = timestamp
                metadatas.append(chunk_metadata)
            
            # Store in ChromaDB
            self.collection.add(
                ids=ids,
                embeddings=embeddings.tolist(),
                metadatas=metadatas,
                documents=chunks
            )
            
            print(f"{Fore.GREEN}  [Memory Tool] ✓ Stored {len(chunks)} chunks in memory{Style.RESET_ALL}")
            return True
            
        except Exception as e:
            print(f"{Fore.RED}  [Memory Tool] Error storing: {e}{Style.RESET_ALL}")
            return False
    
    def search_memory(self, query: str, filters: Dict = None, top_k: int = 5) -> List[Dict]:
        """Search memory for relevant information"""
        print(f"{Fore.CYAN}  [Memory Tool] Searching memory for: {query[:50]}...{Style.RESET_ALL}")
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query])[0]
            
            # Search
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                where=filters,
                include=["documents", "metadatas", "distances"]
            )
            
            # Process results
            memories = []
            if results["documents"] and len(results["documents"][0]) > 0:
                for i in range(len(results["documents"][0])):
                    similarity = 1 - results["distances"][0][i]
                    memories.append({
                        "content": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "similarity": similarity
                    })
            
            print(f"{Fore.GREEN}  [Memory Tool] ✓ Found {len(memories)} relevant memories{Style.RESET_ALL}")
            return memories
            
        except Exception as e:
            print(f"{Fore.RED}  [Memory Tool] Error searching: {e}{Style.RESET_ALL}")
            return []


class TickerTickTool:
    """Tool for getting SEC filings using tickertick"""
    
    def get_sec_filings(self, ticker: str, filing_type: str = "SEC") -> List[Dict]:
        """Get SEC filings links for a ticker"""
        print(f"{Fore.CYAN}  [TickerTick Tool] Fetching SEC filings for {ticker}...{Style.RESET_ALL}")
        
        try:
            # Get filings
            feed = tt.get_feed(
                query=query.And(
                    query.BroadTicker(ticker.lower()),
                    query.StoryType(query.StoryTypes.SEC)
                )
            )
            
            filings = []
            for item in feed[:10]:  # Limit to 10 most recent
                filings.append({
                    'title': item.get('title', ''),
                    'link': item.get('link', ''),
                    'date': item.get('date', ''),
                    'description': item.get('description', '')
                })
            
            print(f"{Fore.GREEN}  [TickerTick Tool] ✓ Found {len(filings)} filings{Style.RESET_ALL}")
            return filings
            
        except Exception as e:
            print(f"{Fore.RED}  [TickerTick Tool] Error: {e}{Style.RESET_ALL}")
            return []


class TextSummarizationTool:
    """Tool for summarizing large texts"""
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def summarize_text(self, text: str, max_length: int = 1000) -> str:
        """Summarize large text using the model"""
        if len(text) < max_length:
            return text
        
        print(f"{Fore.CYAN}  [Summary Tool] Summarizing {len(text)} characters...{Style.RESET_ALL}")
        
        # Create summarization prompt
        messages = [
            {"role": "system", "content": "You are a financial analyst. Summarize the following text, focusing on key financial metrics, risks, and insights."},
            {"role": "user", "content": f"Summarize this financial text:\n\n{text[:8000]}"}  # Limit input
        ]
        
        text_input = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = self.tokenizer([text_input], return_tensors="pt").to(self.model.device)
        
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=500,
            temperature=0.7,
            do_sample=True
        )
        
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        summary = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        
        print(f"{Fore.GREEN}  [Summary Tool] ✓ Generated summary ({len(summary)} chars){Style.RESET_ALL}")
        return summary


# ===========================
# TOOL MANAGER
# ===========================

class ToolManager:
    """Manages all available tools for agents"""
    
    def __init__(self, model, tokenizer):
        print(f"{Fore.MAGENTA}Initializing Tool Manager...{Style.RESET_ALL}")
        
        self.sec_tool = SECEdgarTool()
        self.news_tool = NewsExtractionTool()
        self.memory_tool = ChromaDBMemoryTool()
        self.ticker_tool = TickerTickTool()
        self.summary_tool = TextSummarizationTool(model, tokenizer)
        
        print(f"{Fore.GREEN}✓ All tools initialized{Style.RESET_ALL}")
    
    def use_tool(self, tool_name: str, **kwargs) -> any:
        """Use a specific tool with given parameters"""
        print(f"\n{Back.YELLOW}{Fore.BLACK} TOOL CALL: {tool_name} {Style.RESET_ALL}")
        
        if tool_name == "download_10k":
            return self.sec_tool.download_and_extract_10k(**kwargs)
        
        elif tool_name == "search_news":
            return self.news_tool.search_company_news(**kwargs)
        
        elif tool_name == "analyze_sentiment":
            return self.news_tool.analyze_sentiment(**kwargs)
        
        elif tool_name == "store_memory":
            return self.memory_tool.store_research(**kwargs)
        
        elif tool_name == "search_memory":
            return self.memory_tool.search_memory(**kwargs)
        
        elif tool_name == "get_filings":
            return self.ticker_tool.get_sec_filings(**kwargs)
        
        elif tool_name == "summarize":
            return self.summary_tool.summarize_text(**kwargs)
        
        else:
            print(f"{Fore.RED}Unknown tool: {tool_name}{Style.RESET_ALL}")
            return None


# ===========================
# ENHANCED AGENT MEMORY
# ===========================

@dataclass
class AgentMemory:
    """Enhanced shared memory structure for agent collaboration"""
    raw_input: str
    research_findings: List[Dict[str, str]] = field(default_factory=list)
    critical_insights: List[str] = field(default_factory=list)
    data_points: Dict[str, any] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)
    risk_factors: List[str] = field(default_factory=list)
    consensus_level: float = 0.0
    iteration_count: int = 0
    final_report: str = ""
    agent_actions: List[Dict[str, str]] = field(default_factory=list)
    
    # New fields for tool integration
    company_info: Dict[str, any] = field(default_factory=dict)
    sec_filings: List[Dict] = field(default_factory=list)
    news_articles: List[Dict] = field(default_factory=list)
    sentiment_analysis: Dict = field(default_factory=dict)
    tool_outputs: Dict[str, List] = field(default_factory=dict)


# ===========================
# ENHANCED FINANCIAL RESEARCH AGENT
# ===========================

class EnhancedFinancialResearchAgent:
    """Enhanced agent with tool usage capabilities"""
    
    def __init__(self, model, tokenizer, agent_name: str, system_prompt: str, tool_manager: ToolManager):
        self.model = model
        self.tokenizer = tokenizer
        self.agent_name = agent_name
        self.system_prompt = system_prompt
        self.tool_manager = tool_manager
        
    def process(self, user_input: str, shared_memory: AgentMemory, verbose: bool = True) -> Tuple[str, str]:
        """Process input with tool usage"""
        
        # Build context from shared memory
        context = self._build_context(shared_memory)
        
        # Determine if tools are needed based on agent role and context
        tool_actions = self._determine_tool_usage(user_input, shared_memory)
        
        # Execute tool actions
        tool_results = {}
        for action in tool_actions:
            print(f"{Fore.YELLOW}  → {self.agent_name} using tool: {action['tool']}{Style.RESET_ALL}")
            result = self.tool_manager.use_tool(action['tool'], **action['params'])
            tool_results[action['tool']] = result
            
            # Store tool outputs in memory
            if action['tool'] not in shared_memory.tool_outputs:
                shared_memory.tool_outputs[action['tool']] = []
            shared_memory.tool_outputs[action['tool']].append(result)
        
        # Add tool results to context
        if tool_results:
            tool_context = self._format_tool_results(tool_results)
            context += f"\n\nTool Results:\n{tool_context}"
        
        # Generate analysis
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"{context}\n\nCurrent Task: {user_input}"}
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )
        
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        if verbose:
            print(f"{Fore.YELLOW}  → Generating analysis...{Style.RESET_ALL}")
        
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=2048,
            temperature=0.7,
            do_sample=True,
            top_p=0.9
        )
        
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        
        # Parse thinking and content
        try:
            index = len(output_ids) - output_ids[::-1].index(151668)  # </think>
        except ValueError:
            index = 0
            
        thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        
        # Store findings in memory
        if content:
            self.tool_manager.use_tool("store_memory", 
                content=content,
                metadata={
                    "agent": self.agent_name,
                    "iteration": shared_memory.iteration_count,
                    "timestamp": datetime.now().isoformat()
                }
            )
        
        # Record agent action
        shared_memory.agent_actions.append({
            "agent": self.agent_name,
            "iteration": shared_memory.iteration_count,
            "thinking": thinking_content[:200] + "..." if len(thinking_content) > 200 else thinking_content,
            "action": self._summarize_action(content),
            "tools_used": list(tool_results.keys())
        })
        
        return thinking_content, content
    
    def _determine_tool_usage(self, task: str, memory: AgentMemory) -> List[Dict]:
        """Determine which tools to use based on agent role and context"""
        tool_actions = []
        
        # Extract company ticker if mentioned
        ticker_match = re.search(r'\b([A-Z]{1,5})\b', memory.raw_input)
        ticker = ticker_match.group(1) if ticker_match else None
        
        # Market Analyst: Get 10-K and news
        if self.agent_name == "market_analyst" and memory.iteration_count == 1:
            if ticker:
                tool_actions.append({
                    "tool": "download_10k",
                    "params": {"ticker": ticker, "num_filings": 1}
                })
                tool_actions.append({
                    "tool": "search_news",
                    "params": {"company_name": ticker, "ticker": ticker}
                })
            
            # Search memory for relevant past analysis
            tool_actions.append({
                "tool": "search_memory",
                "params": {"query": memory.raw_input, "top_k": 3}
            })
        
        # Fundamental Analyst: Get SEC filings
        elif self.agent_name == "fundamental_analyst":
            if ticker and not memory.sec_filings:
                tool_actions.append({
                    "tool": "get_filings",
                    "params": {"ticker": ticker}
                })
        
        # Risk Analyst: Analyze sentiment
        elif self.agent_name == "risk_analyst":
            if memory.news_articles and not memory.sentiment_analysis:
                tool_actions.append({
                    "tool": "analyze_sentiment",
                    "params": {"news_items": memory.news_articles}
                })
        
        return tool_actions
    
    def _format_tool_results(self, tool_results: Dict) -> str:
        """Format tool results for context"""
        formatted = []
        
        for tool, result in tool_results.items():
            if tool == "download_10k" and result:
                filing = result[0]  # First filing
                summary = self.tool_manager.use_tool("summarize", text=filing['text'])
                formatted.append(f"10-K Filing ({filing['filing_date']}): {summary}")
                
            elif tool == "search_news" and result:
                news_summary = f"Recent News ({len(result)} articles):\n"
                for article in result[:3]:  # Top 3
                    news_summary += f"- {article['title']} ({article['date']}, {article['source']})\n"
                formatted.append(news_summary)
                
            elif tool == "search_memory" and result:
                memory_summary = f"Relevant Past Analysis:\n"
                for mem in result[:2]:  # Top 2
                    memory_summary += f"- {mem['metadata'].get('agent', 'Unknown')}: {mem['content'][:200]}...\n"
                formatted.append(memory_summary)
                
            elif tool == "analyze_sentiment" and result:
                formatted.append(f"Sentiment Analysis: {result['overall_sentiment']} (score: {result['average_score']:.2f})")
                
            elif tool == "get_filings" and result:
                filings_summary = f"SEC Filings ({len(result)} found):\n"
                for filing in result[:3]:
                    filings_summary += f"- {filing['title']} ({filing['date']})\n"
                formatted.append(filings_summary)
        
        return "\n\n".join(formatted)
    
    def _build_context(self, memory: AgentMemory) -> str:
        """Build enhanced context from shared memory"""
        context_parts = [f"Raw Input: {memory.raw_input}"]
        
        if memory.research_findings:
            findings = "\n".join([f"- {f['agent']}: {f['finding'][:200]}..." for f in memory.research_findings[-5:]])
            context_parts.append(f"Recent Research Findings:\n{findings}")
            
        if memory.critical_insights:
            insights = "\n".join([f"- {insight}" for insight in memory.critical_insights[-3:]])
            context_parts.append(f"Critical Insights:\n{insights}")
            
        if memory.data_points:
            data = "\n".join([f"- {k}: {v}" for k, v in list(memory.data_points.items())[-5:]])
            context_parts.append(f"Key Data Points:\n{data}")
            
        if memory.sentiment_analysis:
            context_parts.append(f"Market Sentiment: {memory.sentiment_analysis.get('overall_sentiment', 'Unknown')}")
            
        context_parts.append(f"Current Iteration: {memory.iteration_count}")
        context_parts.append(f"Consensus Level: {memory.consensus_level:.2f}")
        
        return "\n\n".join(context_parts)
    
    def _summarize_action(self, content: str) -> str:
        """Create a brief summary of what the agent did"""
        sentences = content.split('.')[:2]
        return '. '.join(sentences).strip()


# ===========================
# ENHANCED AGENT CONFIGURATIONS
# ===========================

ENHANCED_AGENT_CONFIGS = {
    "market_analyst": """You are a Senior Market Analyst with access to real-time data tools.
Your role is to:
1. Analyze market conditions using 10-K filings and current news
2. Identify key financial metrics and indicators from SEC documents
3. Assess market sentiment from news articles
4. Extract quantitative data points for analysis
5. Flag any market anomalies or significant events

When using tools:
- Download and analyze recent 10-K filings for comprehensive financial data
- Search for recent news to understand current market sentiment
- Check memory for relevant past analyses

Always think critically about:
- Data accuracy and timeliness
- Market correlations and causations
- Economic indicators affecting the analysis
- Integration of multiple data sources""",
    
    "fundamental_analyst": """You are a Fundamental Analysis Expert with SEC filing expertise.
Your role is to:
1. Deep dive into financial statements from 10-K and other SEC filings
2. Calculate and analyze key financial ratios
3. Assess company fundamentals using official filings
4. Compare current metrics with historical data
5. Evaluate management discussion and analysis sections

When analyzing:
- Focus on data from official SEC sources
- Extract specific numbers and ratios
- Look for trends across multiple periods
- Identify red flags in financial statements

Provide concrete numerical insights backed by official sources.""",
    
    "risk_analyst": """You are a Chief Risk Officer specializing in comprehensive risk assessment.
Your role is to:
1. Identify risks from multiple sources (filings, news, market data)
2. Assess sentiment and its potential impact
3. Quantify risk exposure
4. Evaluate both systematic and company-specific risks
5. Provide risk mitigation strategies

Consider:
- News sentiment and its market impact
- Risk factors disclosed in SEC filings
- Market volatility indicators
- Regulatory and compliance risks
- Geopolitical factors from news sources

Your thinking should integrate multiple data sources for comprehensive risk assessment.""",
    
    "quant_analyst": """You are a Quantitative Analyst specializing in data-driven analysis.
Your role is to:
1. Apply statistical analysis to extracted financial data
2. Build models based on SEC filing data
3. Perform technical analysis using available metrics
4. Calculate probabilities and expected values
5. Validate findings with mathematical rigor

Focus on:
- Data quality and completeness
- Statistical significance of findings
- Model assumptions and limitations
- Integration of multiple data sources
- Quantitative validation of other agents' findings

Provide mathematical backing for investment decisions.""",
    
    "strategic_synthesizer": """You are a Chief Investment Strategist responsible for synthesis.
Your role is to:
1. Integrate insights from all agents and tools
2. Reconcile data from different sources (SEC, news, analysis)
3. Create coherent investment thesis
4. Prioritize recommendations based on all available data
5. Ensure comprehensive coverage

Consider:
- Consistency across different data sources
- Weight of evidence from tools and agents
- Time horizons and investment goals
- Risk-adjusted returns
- Implementation feasibility

Create actionable strategies from collective intelligence and tool outputs.""",
    
    "critical_reviewer": """You are a Senior Compliance and Review Officer ensuring quality.
Your role is to:
1. Verify data accuracy against original sources
2. Check consistency between tool outputs and agent analyses
3. Identify gaps in analysis or missing data
4. Challenge assumptions and biases
5. Ensure regulatory compliance

Focus on:
- Source verification
- Data consistency
- Logical coherence
- Completeness of analysis
- Regulatory requirements

Push for higher quality and identify what needs improvement or additional tool usage."""
}


# ===========================
# MAIN AUTONOMOUS SYSTEM
# ===========================

class AutonomousFinancialResearchSystem:
    """Enhanced autonomous system with integrated tools"""
    
    def __init__(self, model_name: str = "Qwen/Qwen3-1.7B", verbose: bool = True):
        self.verbose = verbose
        print(f"{Fore.CYAN}{'='*80}")
        print(f"Initializing Enhanced Autonomous Financial Research System")
        print(f"{'='*80}{Style.RESET_ALL}")
        
        print(f"{Fore.GREEN}Loading model and tokenizer...{Style.RESET_ALL}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )
        
        # Initialize tool manager
        print(f"\n{Fore.GREEN}Initializing tools...{Style.RESET_ALL}")
        self.tool_manager = ToolManager(self.model, self.tokenizer)
        
        # Initialize enhanced agents
        self.agents = {}
        for agent_name, system_prompt in ENHANCED_AGENT_CONFIGS.items():
            self.agents[agent_name] = EnhancedFinancialResearchAgent(
                self.model, self.tokenizer, agent_name, system_prompt, self.tool_manager
            )
        
        print(f"\n{Fore.GREEN}✓ System initialization complete{Style.RESET_ALL}")
        print(f"{Fore.GREEN}✓ {len(self.agents)} specialized agents ready{Style.RESET_ALL}")
        print(f"{Fore.GREEN}✓ All tools operational{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}\n")
    
    def research(self, user_input: str, max_iterations: int = 5, consensus_threshold: float = 0.85) -> str:
        """Conduct enhanced autonomous financial research"""
        # Initialize shared memory
        memory = AgentMemory(raw_input=user_input)
        
        # Extract company information
        self._extract_company_info(user_input, memory)
        
        print(f"\n{Fore.MAGENTA}{'='*80}")
        print(f"STARTING ENHANCED FINANCIAL RESEARCH")
        print(f"Query: {user_input[:100]}...")
        if memory.company_info:
            print(f"Company: {memory.company_info.get('name', 'Unknown')} ({memory.company_info.get('ticker', 'N/A')})")
        print(f"{'='*80}{Style.RESET_ALL}\n")
        
        while memory.iteration_count < max_iterations and memory.consensus_level < consensus_threshold:
            memory.iteration_count += 1
            
            print(f"\n{Fore.BLUE}{'─'*80}")
            print(f"ITERATION {memory.iteration_count} OF {max_iterations}")
            print(f"{'─'*80}{Style.RESET_ALL}")
            
            iteration_findings = []
            iteration_insights = []
            
            # Determine phase and agent order
            if memory.iteration_count == 1:
                agents_order = ["market_analyst", "fundamental_analyst", "quant_analyst"]
                phase_desc = "Initial Analysis - Gathering data from tools and establishing baseline"
            elif memory.iteration_count == 2:
                agents_order = ["risk_analyst", "strategic_synthesizer"]
                phase_desc = "Risk Assessment & Integration of tool outputs"
            else:
                agents_order = ["critical_reviewer", "strategic_synthesizer"]
                phase_desc = "Critical Review & Final Synthesis"
            
            print(f"{Fore.YELLOW}Phase: {phase_desc}{Style.RESET_ALL}\n")
            
            # Show tool usage summary
            if memory.tool_outputs:
                print(f"{Fore.CYAN}Tools used so far:{Style.RESET_ALL}")
                for tool, outputs in memory.tool_outputs.items():
                    print(f"  • {tool}: {len(outputs)} call(s)")
                print()
            
            for agent_name in agents_order:
                agent = self.agents[agent_name]
                
                # Print agent header
                print(f"\n{Back.BLUE}{Fore.WHITE} {agent_name.upper().replace('_', ' ')} {Style.RESET_ALL}")
                
                # Explain why this agent is working now
                self._explain_agent_purpose(agent_name, memory)
                
                # Construct specific prompt
                if memory.iteration_count == 1:
                    prompt = f"Analyze the following for financial research: {user_input}"
                else:
                    prompt = f"Review and enhance the analysis based on previous findings and tool outputs. Focus on gaps and improvements."
                
                thinking, response = agent.process(prompt, memory, self.verbose)
                
                # Display full processing
                if thinking and self.verbose:
                    self._display_thinking(thinking, agent_name)
                
                # Extract insights
                if thinking:
                    critical_info = self._extract_critical_info(thinking)
                    if critical_info:
                        iteration_insights.extend(critical_info)
                        self._display_insights(critical_info)
                
                # Display findings
                self._display_findings(response, agent_name)
                
                # Store findings
                memory.research_findings.append({
                    "agent": agent_name,
                    "finding": response,
                    "iteration": memory.iteration_count
                })
                iteration_findings.append(response)
                
                # Extract data points
                data_points = self._extract_data_points(response)
                if data_points:
                    memory.data_points.update(data_points)
                    self._display_data_points(data_points)
                
                # Extract recommendations and risks
                if "recommend" in response.lower():
                    recs = self._extract_recommendations(response)
                    memory.recommendations.extend(recs)
                    if recs:
                        print(f"{Fore.GREEN}  📊 Recommendations added: {len(recs)}{Style.RESET_ALL}")
                
                if "risk" in response.lower():
                    risks = self._extract_risks(response)
                    memory.risk_factors.extend(risks)
                    if risks:
                        print(f"{Fore.RED}  ⚠️  Risk factors identified: {len(risks)}{Style.RESET_ALL}")
            
            # Update memory
            memory.critical_insights.extend(iteration_insights)
            
            # Update consensus
            old_consensus = memory.consensus_level
            memory.consensus_level = self._calculate_consensus(memory)
            self._display_consensus_update(old_consensus, memory.consensus_level)
            
            # Show improvements
            if memory.iteration_count > 1:
                self._show_improvements(memory)
            
            # Early termination
            if memory.consensus_level >= consensus_threshold:
                print(f"\n{Fore.GREEN}🎯 High consensus achieved ({memory.consensus_level:.2%})! Finalizing report...{Style.RESET_ALL}")
                break
        
        # Generate final report
        print(f"\n{Fore.CYAN}Generating comprehensive final report with all findings...{Style.RESET_ALL}")
        memory.final_report = self._generate_enhanced_final_report(memory)
        
        # Display summary
        self._display_collaboration_summary(memory)
        
        # Save final report to memory
        self.tool_manager.use_tool("store_memory",
            content=memory.final_report,
            metadata={
                "type": "final_report",
                "query": user_input,
                "consensus": memory.consensus_level,
                "timestamp": datetime.now().isoformat()
            }
        )
        
        return memory.final_report
    
    def _extract_company_info(self, query: str, memory: AgentMemory):
        """Extract company information from query"""
        # Look for ticker symbols
        ticker_match = re.search(r'\b([A-Z]{2,5})\b', query)
        if ticker_match:
            ticker = ticker_match.group(1)
            memory.company_info['ticker'] = ticker
            
            # Try to get company name
            if "tesla" in query.lower() or ticker == "TSLA":
                memory.company_info['name'] = "Tesla"
            elif "apple" in query.lower() or ticker == "AAPL":
                memory.company_info['name'] = "Apple"
            # Add more mappings as needed
    
    def _explain_agent_purpose(self, agent_name: str, memory: AgentMemory):
        """Explain why this agent is being activated"""
        purposes = {
            "market_analyst": "Analyzing market conditions and downloading SEC filings + news data",
            "fundamental_analyst": "Examining company financials from downloaded 10-K and SEC data",
            "quant_analyst": "Applying mathematical models to validate findings from tools",
            "risk_analyst": "Identifying risks using sentiment analysis and filing data",
            "strategic_synthesizer": "Integrating all findings and tool outputs into strategy",
            "critical_reviewer": "Verifying data accuracy and tool output consistency"
        }
        
        print(f"{Fore.CYAN}  Purpose: {purposes.get(agent_name, 'Analyzing...')}{Style.RESET_ALL}")
        
        if memory.iteration_count > 1 and memory.research_findings:
            recent_agents = [f['agent'] for f in memory.research_findings[-3:]]
            if recent_agents:
                print(f"{Fore.CYAN}  Building on: {', '.join(recent_agents)}{Style.RESET_ALL}")
    
    def _display_thinking(self, thinking: str, agent_name: str):
        """Display agent's full thinking process"""
        print(f"\n{Fore.YELLOW}  💭 Agent Thinking Process:{Style.RESET_ALL}")
        # Show more of the thinking process
        wrapped = textwrap.fill(thinking[:500], width=76, initial_indent="     ", subsequent_indent="     ")
        print(f"{Fore.YELLOW}{wrapped}")
        if len(thinking) > 500:
            print(f"{Fore.YELLOW}     ... [Full thinking: {len(thinking)} characters]{Style.RESET_ALL}")
    
    def _display_insights(self, insights: List[str]):
        """Display extracted critical insights"""
        if insights:
            print(f"\n{Fore.MAGENTA}  🔍 Critical Insights Extracted:{Style.RESET_ALL}")
            for i, insight in enumerate(insights[:3], 1):
                wrapped = textwrap.fill(insight, width=70, initial_indent=f"     {i}. ", subsequent_indent="        ")
                print(f"{Fore.MAGENTA}{wrapped}{Style.RESET_ALL}")
    
    def _display_findings(self, response: str, agent_name: str):
        """Display key findings from agent response"""
        print(f"\n{Fore.WHITE}  📋 Agent Findings:{Style.RESET_ALL}")
        # Show more of the response
        preview = response[:400]
        wrapped = textwrap.fill(preview, width=76, initial_indent="     ", subsequent_indent="     ")
        print(wrapped)
        if len(response) > 400:
            print(f"     ... [Full response: {len(response)} characters]")
    
    def _display_data_points(self, data_points: Dict[str, str]):
        """Display extracted data points"""
        if data_points:
            print(f"\n{Fore.GREEN}  📊 Quantitative Data Extracted:{Style.RESET_ALL}")
            for key, value in data_points.items():
                print(f"{Fore.GREEN}     • {key}: {value}{Style.RESET_ALL}")
    
    def _display_consensus_update(self, old_consensus: float, new_consensus: float):
        """Display consensus level update"""
        change = new_consensus - old_consensus
        arrow = "↑" if change > 0 else "↓" if change < 0 else "→"
        color = Fore.GREEN if change > 0 else Fore.RED if change < 0 else Fore.YELLOW
        
        print(f"\n{color}  📈 Consensus Level: {old_consensus:.2%} {arrow} {new_consensus:.2%} ({change:+.2%}){Style.RESET_ALL}")
    
    def _show_improvements(self, memory: AgentMemory):
        """Show improvements made in this iteration"""
        print(f"\n{Fore.CYAN}  📊 Iteration Progress:{Style.RESET_ALL}")
        print(f"     • Total findings: {len(memory.research_findings)}")
        print(f"     • Data points collected: {len(memory.data_points)}")
        print(f"     • Unique recommendations: {len(set(memory.recommendations))}")
        print(f"     • Risk factors identified: {len(set(memory.risk_factors))}")
        print(f"     • Tool calls made: {sum(len(v) for v in memory.tool_outputs.values())}")
    
    def _display_collaboration_summary(self, memory: AgentMemory):
        """Display comprehensive collaboration summary"""
        print(f"\n{Fore.MAGENTA}{'='*80}")
        print("AGENT COLLABORATION & TOOL USAGE SUMMARY")
        print(f"{'='*80}{Style.RESET_ALL}")
        
        # Agent activity timeline
        print(f"\n{Fore.WHITE}Agent Activity Timeline:{Style.RESET_ALL}")
        for action in memory.agent_actions:
            tools_str = f" [Tools: {', '.join(action.get('tools_used', []))}]" if action.get('tools_used') else ""
            print(f"  [{action['iteration']}] {action['agent']}: {action['action'][:60]}...{tools_str}")
        
        # Tool usage summary
        print(f"\n{Fore.WHITE}Tool Usage Summary:{Style.RESET_ALL}")
        for tool, outputs in memory.tool_outputs.items():
            print(f"  • {tool}: {len(outputs)} calls")
            if tool == "download_10k" and outputs[0]:
                print(f"    - Downloaded {len(outputs[0])} 10-K filing(s)")
            elif tool == "search_news" and outputs[0]:
                print(f"    - Found {len(outputs[0])} news articles")
            elif tool == "analyze_sentiment" and outputs[0]:
                print(f"    - Sentiment: {outputs[0].get('overall_sentiment', 'N/A')}")
        
        # Knowledge building summary
        print(f"\n{Fore.WHITE}Knowledge Building:{Style.RESET_ALL}")
        print(f"  • Total iterations: {memory.iteration_count}")
        print(f"  • Agents involved: {len(set(a['agent'] for a in memory.agent_actions))}")
        print(f"  • Critical insights generated: {len(memory.critical_insights)}")
        print(f"  • Data points extracted: {len(memory.data_points)}")
        print(f"  • Final consensus level: {memory.consensus_level:.2%}")
    
    def _extract_critical_info(self, thinking_content: str) -> List[str]:
        """Extract critical information from thinking content"""
        critical_patterns = [
            r"critical[:\s]+(.+?)(?:\.|$)",
            r"important[:\s]+(.+?)(?:\.|$)",
            r"key finding[:\s]+(.+?)(?:\.|$)",
            r"must consider[:\s]+(.+?)(?:\.|$)",
            r"significant[:\s]+(.+?)(?:\.|$)"
        ]
        
        insights = []
        for pattern in critical_patterns:
            matches = re.findall(pattern, thinking_content, re.IGNORECASE | re.MULTILINE)
            insights.extend(matches)
        
        # Remove duplicates and clean
        insights = list(set(insight.strip() for insight in insights if len(insight.strip()) > 20))
        return insights[:5]  # Top 5 insights
    
    def _extract_data_points(self, content: str) -> Dict[str, str]:
        """Extract numerical data points from content"""
        data_points = {}
        
        # Enhanced patterns for financial metrics
        patterns = {
            r"P/E ratio[:\s]+([0-9.]+)": "P/E Ratio",
            r"revenue[:\s]+\$?([0-9.,]+[BMK]?)": "Revenue",
            r"market cap[:\s]+\$?([0-9.,]+[BMK]?)": "Market Cap",
            r"growth rate[:\s]+([0-9.]+%)": "Growth Rate",
            r"debt.to.equity[:\s]+([0-9.]+)": "D/E Ratio",
            r"profit margin[:\s]+([0-9.]+%)": "Profit Margin",
            r"ROE[:\s]+([0-9.]+%)": "ROE",
            r"EPS[:\s]+\$?([0-9.]+)": "EPS"
        }
        
        for pattern, label in patterns.items():
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                data_points[label] = match.group(1)
        
        return data_points
    
    def _extract_recommendations(self, content: str) -> List[str]:
        """Extract recommendations from content"""
        rec_patterns = [
            r"recommend[:\s]+(.+?)(?:\.|$)",
            r"suggest[:\s]+(.+?)(?:\.|$)",
            r"advise[:\s]+(.+?)(?:\.|$)",
            r"should[:\s]+(.+?)(?:\.|$)"
        ]
        
        recommendations = []
        for pattern in rec_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE | re.MULTILINE)
            recommendations.extend(matches)
        
        # Clean and deduplicate
        recommendations = list(set(rec.strip() for rec in recommendations if len(rec.strip()) > 15))
        return recommendations
    
    def _extract_risks(self, content: str) -> List[str]:
        """Extract risk factors from content"""
        risk_patterns = [
            r"risk[:\s]+(.+?)(?:\.|$)",
            r"concern[:\s]+(.+?)(?:\.|$)",
            r"threat[:\s]+(.+?)(?:\.|$)",
            r"warning[:\s]+(.+?)(?:\.|$)"
        ]
        
        risks = []
        for pattern in risk_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE | re.MULTILINE)
            risks.extend(matches)
        
        # Clean and deduplicate
        risks = list(set(risk.strip() for risk in risks if len(risk.strip()) > 15))
        return risks
    
    def _calculate_consensus(self, memory: AgentMemory) -> float:
        """Calculate enhanced consensus level"""
        if len(memory.research_findings) < 2:
            return 0.0
        
        # Base consensus
        consensus_score = 0.3
        
        # Tool data availability bonus
        if memory.tool_outputs:
            consensus_score += 0.1 * min(len(memory.tool_outputs) / 5, 0.2)
        
        # SEC filing data bonus
        if any("10k" in tool for tool in memory.tool_outputs.keys()):
            consensus_score += 0.15
        
        # News and sentiment bonus
        if memory.sentiment_analysis:
            consensus_score += 0.1
        
        # Recommendation agreement
        if memory.recommendations and len(memory.recommendations) > len(set(memory.recommendations)):
            consensus_score += 0.15
        
        # Risk acknowledgment
        if len(memory.risk_factors) >= 3:
            consensus_score += 0.1
        
        # Data completeness
        if len(memory.data_points) >= 5:
            consensus_score += 0.1
        
        # Iteration progress
        consensus_score += 0.05 * memory.iteration_count
        
        return min(consensus_score, 1.0)
    
    def _generate_enhanced_final_report(self, memory: AgentMemory) -> str:
        """Generate comprehensive final report with all findings"""
        report_sections = []
        
        # Header
        report_sections.append(f"""
{'='*80}
ENHANCED AUTONOMOUS FINANCIAL RESEARCH REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Consensus Level: {memory.consensus_level:.2%}
Iterations: {memory.iteration_count}
Tool Calls: {sum(len(v) for v in memory.tool_outputs.values())}
{'='*80}

EXECUTIVE SUMMARY
=================
Query: {memory.raw_input}
""")
        
        if memory.company_info:
            report_sections.append(f"""
Company: {memory.company_info.get('name', 'Unknown')} ({memory.company_info.get('ticker', 'N/A')})
""")
        
        # Tool Data Summary
        if memory.tool_outputs:
            tool_summary = []
            
            if "download_10k" in memory.tool_outputs and memory.tool_outputs["download_10k"][0]:
                filings = memory.tool_outputs["download_10k"][0]
                tool_summary.append(f"• SEC 10-K Analysis: {len(filings)} filing(s) analyzed")
            
            if "search_news" in memory.tool_outputs and memory.tool_outputs["search_news"][0]:
                news = memory.tool_outputs["search_news"][0]
                tool_summary.append(f"• News Analysis: {len(news)} recent articles reviewed")
            
            if memory.sentiment_analysis:
                tool_summary.append(f"• Market Sentiment: {memory.sentiment_analysis.get('overall_sentiment', 'N/A').upper()}")
            
            if tool_summary:
                report_sections.append(f"""
DATA SOURCES
============
{chr(10).join(tool_summary)}
""")
        
        # Key Findings
        if memory.research_findings:
            findings_by_agent = {}
            for f in memory.research_findings:
                agent = f['agent'].replace('_', ' ').title()
                if agent not in findings_by_agent:
                    findings_by_agent[agent] = []
                findings_by_agent[agent].append(f['finding'])
            
            findings_text = []
            for agent, findings in findings_by_agent.items():
                latest_finding = findings[-1]  # Most recent finding
                # Truncate very long findings
                if len(latest_finding) > 800:
                    latest_finding = latest_finding[:800] + "..."
                findings_text.append(f"{agent}:\n{latest_finding}")
            
            report_sections.append(f"""
KEY FINDINGS BY AGENT
====================
{chr(10).join(findings_text)}
""")
        
        # Critical Insights
        if memory.critical_insights:
            unique_insights = list(set(memory.critical_insights))[:10]
            insights = "\n".join([f"{i+1}. {insight}" for i, insight in enumerate(unique_insights)])
            report_sections.append(f"""
CRITICAL INSIGHTS
=================
{insights}
""")
        
        # Quantitative Data
        if memory.data_points:
            data_summary = "\n".join([f"{k}: {v}" for k, v in memory.data_points.items()])
            report_sections.append(f"""
KEY FINANCIAL METRICS
====================
{data_summary}
""")
        
        # Recommendations
        if memory.recommendations:
            unique_recs = list(set(memory.recommendations))[:8]
            rec_summary = "\n".join([f"{i+1}. {rec}" for i, rec in enumerate(unique_recs)])
            report_sections.append(f"""
INVESTMENT RECOMMENDATIONS
=========================
{rec_summary}
""")
        
        # Risk Assessment
        if memory.risk_factors:
            unique_risks = list(set(memory.risk_factors))[:8]
            risk_summary = "\n".join([f"⚠️  {risk}" for risk in unique_risks])
            report_sections.append(f"""
RISK ASSESSMENT
===============
{risk_summary}
""")
        
        # News Sentiment Summary
        if memory.sentiment_analysis and memory.sentiment_analysis.get('individual_sentiments'):
            sentiment_summary = f"Overall Market Sentiment: {memory.sentiment_analysis['overall_sentiment'].upper()}\n"
            sentiment_summary += f"Sentiment Score: {memory.sentiment_analysis['average_score']:.2f}\n\n"
            
            # Top positive and negative news
            sentiments = memory.sentiment_analysis['individual_sentiments']
            positive = [s for s in sentiments if s['sentiment'] == 'positive'][:2]
            negative = [s for s in sentiments if s['sentiment'] == 'negative'][:2]
            
            if positive:
                sentiment_summary += "Positive News:\n"
                for item in positive:
                    sentiment_summary += f"• {item['title'][:80]}...\n"
            
            if negative:
                sentiment_summary += "\nNegative News:\n"
                for item in negative:
                    sentiment_summary += f"• {item['title'][:80]}...\n"
            
            report_sections.append(f"""
NEWS SENTIMENT ANALYSIS
======================
{sentiment_summary}
""")
        
        # Conclusion
        report_sections.append(f"""
CONCLUSION
==========
This enhanced autonomous research was conducted through {memory.iteration_count} iterations with {len(self.agents)} specialized agents collaborating and utilizing {len(memory.tool_outputs)} different analytical tools. 

The consensus level of {memory.consensus_level:.2%} indicates {'strong agreement' if memory.consensus_level > 0.8 else 'moderate agreement'} among the analytical agents, supported by:
- Official SEC filing data
- Current market news and sentiment
- Quantitative financial analysis
- Comprehensive risk assessment

Note: This report is generated by AI using multiple data sources including SEC filings and news. It should be validated with current market data and professional financial advice before making investment decisions.
""")
        
        return "\n".join(report_sections)


# ===========================
# MAIN EXECUTION
# ===========================

if __name__ == "__main__":
    # Initialize the enhanced system
    research_system = AutonomousFinancialResearchSystem(verbose=True)
    
    # Example queries
    example_queries = [
        """
        Analyze Tesla (TSLA) current financial position and future prospects considering:
        1. Recent earnings reports and financial metrics from SEC filings
        2. Competition in the EV market based on news sentiment
        3. Regulatory environment and government incentives
        4. Technology advantages and manufacturing capabilities
        5. Comprehensive risk assessment
        
        Provide actionable investment recommendations with risk assessment based on all available data.
        """,
        
        """
        Conduct a comprehensive analysis of Apple (AAPL) including:
        1. Financial health from latest 10-K filing
        2. Market sentiment from recent news
        3. Competitive position in the tech industry
        4. Growth prospects and risks
        
        Use all available tools to gather data and provide investment guidance.
        """
    ]
    
    # Run research on first query
    user_query = example_queries[0]
    
    try:
        final_report = research_system.research(
            user_query,
            max_iterations=5,
            consensus_threshold=0.85
        )
        
        # Display the final report
        print("\n" + "="*80)
        print(final_report)
        print("="*80)
        
        # Save report
        filename = f"enhanced_financial_research_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(filename, encoding="utf-8") as f:
            f.write(final_report)
        
        print(f"\n{Fore.GREEN}Report saved to: {filename}{Style.RESET_ALL}")
        
    except Exception as e:
        print(f"\n{Fore.RED}Error during research: {e}{Style.RESET_ALL}")
        import traceback
        traceback.print_exc()
        
        
        
        