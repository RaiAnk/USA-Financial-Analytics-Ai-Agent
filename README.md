# Autonomous Multi-Agent Financial Research System

An advanced AI-powered financial analysis system that employs six specialized agents working collaboratively to produce professional-grade investment reports by automatically gathering and analyzing data from SEC filings, news sources, and market data.

## 🌟 Key Features

- **6 Specialized AI Agents**: Market Analyst, Fundamental Analyst, Risk Analyst, Quantitative Analyst, Strategic Synthesizer, and Critical Reviewer
- **Automated Data Collection**: Downloads SEC 10-K filings, scrapes news articles, performs sentiment analysis
- **Consensus-Based Analysis**: Achieves 82% agreement among AI agents before generating final reports
- **Memory System**: ChromaDB-powered long-term memory for learning from past analyses
- **Real-Time Processing**: Complete analysis in ~5 minutes vs hours for human teams

## 📋 Prerequisites

- Python 3.10+
- 16GB RAM minimum
- GPU with 8GB VRAM (recommended)
- Hugging Face account token
- Active internet connection

## 📦 Installation

1. Install required packages:
```bash
pip install accelerate transformers colorama requests beautifulsoup4 PyPDF2 chromadb sentence-transformers langchain numpy pandas sec-api pytickertick
```

2. Set up Hugging Face authentication:
   - Replace the token in line 31 with your HuggingFace token
   - Or set environment variable `HF_TOKEN`

## 🚀 Quick Start

```python
from tool8_finalagenticsystem_with_tools_cmd import AutonomousFinancialResearchSystem

# Initialize the system
research_system = AutonomousFinancialResearchSystem(verbose=True)

# Run analysis
report = research_system.research(
    "Analyze Tesla (TSLA) current financial position and future prospects",
    max_iterations=5,
    consensus_threshold=0.85
)

print(report)
```

## 🏗️ System Architecture

### Core Components

1. **Agent Orchestra** - Six specialized agents with distinct roles:
   - **Market Analyst**: Gathers market data and SEC filings
   - **Fundamental Analyst**: Analyzes financial statements and ratios
   - **Risk Analyst**: Identifies and quantifies risks
   - **Quantitative Analyst**: Performs statistical analysis
   - **Strategic Synthesizer**: Integrates findings into coherent strategy
   - **Critical Reviewer**: Validates accuracy and completeness

2. **Tool Suite**:
   - `SECEdgarTool`: Downloads and parses SEC filings
   - `NewsExtractionTool`: Scrapes and analyzes news sentiment
   - `ChromaDBMemoryTool`: Stores and retrieves past analyses
   - `TickerTickTool`: Alternative SEC filing source
   - `TextSummarizationTool`: Condenses long documents

3. **Memory System**:
   - **Working Memory**: Current analysis state and findings
   - **Long-term Memory**: ChromaDB vector database for semantic search

### Workflow

```
User Query → Task Decomposition → Agent Activation → Tool Usage →
Memory Storage → Consensus Building → Report Generation
```

## 📊 Example Output

The system generates comprehensive reports including:
- Executive Summary
- Key Financial Metrics (P/E ratio, revenue growth, debt levels)
- Risk Assessment
- Market Sentiment Analysis
- Investment Recommendations
- Data Source Citations

## 🔧 Configuration

### Adjusting Analysis Parameters

```python
research_system.research(
    query="Your analysis request",
    max_iterations=5,        # Maximum rounds of agent collaboration
    consensus_threshold=0.85 # Required agreement level (0-1)
)
```

### Custom Agent Prompts

Modify agent behavior by editing the `ENHANCED_AGENT_CONFIGS` dictionary in the main script.

## 🧪 Performance Metrics

- **Consensus Level**: 82% average agreement among agents
- **Processing Time**: ~5 minutes for complete analysis
- **Data Coverage**: 200+ pages of documents processed
- **Accuracy**: All metrics traceable to original sources
- **Tool Calls**: Average 10-15 API calls per analysis

## 📁 Project Structure

```
├── tool8_finalagenticsystem_with_tools_cmd.py  # Main system implementation
├── System_Design_And_Architectural.md          # Detailed technical documentation
├── financial_memory_db/                        # ChromaDB persistence directory
└── enhanced_financial_research_*.txt           # Generated reports
```

## ⚠️ Important Notes

1. **API Limits**: SEC EDGAR has rate limits (10 requests/second)
2. **Memory Usage**: ChromaDB stores all analyses permanently
3. **Model Size**: Qwen3-1.7B model requires ~4GB disk space
4. **Network**: Requires stable internet for data fetching

## 🔍 Debugging

Enable verbose mode for detailed execution logs:
```python
research_system = AutonomousFinancialResearchSystem(verbose=True)
```

Check agent actions in the timeline output:
```
[1] market_analyst: Downloading SEC filings... [Tools: download_10k, search_news]
[2] risk_analyst: Analyzing sentiment... [Tools: analyze_sentiment]
```

## 📈 Advanced Usage

### Analyzing Multiple Companies

```python
companies = ["AAPL", "MSFT", "GOOGL"]
for ticker in companies:
    report = research_system.research(f"Analyze {ticker} investment potential")
    save_report(report, f"{ticker}_analysis.txt")
```

### Custom Tool Integration

Add new tools by extending the `ToolManager` class:
```python
class CustomTool:
    def analyze_custom_data(self, **kwargs):
        # Your implementation
        return results
```

## 📚 Documentation

For detailed technical information, see [System_Design_And_Architectural.md](System_Design_And_Architectural.md) which covers:
- Complete architecture diagrams
- Agent collaboration patterns
- Tool implementation details
- Consensus calculation methodology
- Performance optimization strategies

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Real-time market data integration
- Additional financial metrics
- International market support
- Industry-specific analysis templates
- Enhanced visualization capabilities

## 📄 License

This project is for educational and research purposes. Ensure compliance with SEC data usage policies and financial regulations in your jurisdiction.

## 🙏 Acknowledgments

- Hugging Face for model hosting
- SEC EDGAR for public filing access
- ChromaDB for vector database capabilities
- Qwen team for the base language model

## ⚡ Performance Tips

1. **GPU Acceleration**: Ensure CUDA is properly configured for 10x speedup
2. **Caching**: Enable ChromaDB persistence to avoid redundant processing
3. **Batch Processing**: Analyze multiple companies in parallel when possible
4. **Memory Management**: Clear ChromaDB periodically if storage becomes large

## 🐛 Known Issues

- News scraping may be affected by Google's anti-bot measures
- Large 10-K files (>100MB) may cause memory issues
- Consensus calculation may need tuning for specific industries

## 📧 Support

For issues or questions, please:
1. Check the technical documentation
2. Review agent thinking logs in verbose mode
3. Verify all dependencies are correctly installed
4. Ensure API rate limits are not exceeded

---

**Note**: This system provides AI-generated analysis and should not be used as the sole basis for investment decisions. Always consult with qualified financial advisors and perform independent verification of all data.