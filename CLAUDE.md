# DASH - Claude Code Implementation Guide

## What is DASH?

DASH (Distributed Autonomous System Hub) is a personal AI assistant with intelligent multi-model routing. It automatically selects the best LLM based on keywords in the user's prompt.

## Critical Design Constraint

**ONE-CLICK INSTALLATION**: The entire system MUST work with:
1. `unzip dash.zip`
2. Edit `.env` with API keys
3. `docker-compose up -d`
4. Open http://localhost:8080

If any additional steps are required, the implementation has FAILED.

## Architecture Overview

```
Single Docker Container
├── FastAPI Web Server (port 8080)
├── Telegram Bot (webhook)
├── LangGraph Orchestration
│   ├── route → [confirm_tool?] → generate → store_memory → END
│   ├── Skill Detector (regex → browser-use / aider detection)
│   ├── LLM Router Node (keyword → model selection)
│   ├── LLM Execution Node (calls selected client + fallback)
│   ├── Tool Confirmation Node (creates pending tasks for UI)
│   └── Memory Node (Mem0 store)
├── LLM Clients (Kimi, Gemini, Grok, Claude)
├── Memory (Mem0 + embedded Qdrant)
├── Browser Control (Browser-Use, requires confirmation)
└── Self-Coding (Aider + git staging, requires confirmation)
```

## LLM Routing Rules

| User Says | Routes To |
|-----------|-----------|
| (default) | Kimi K2.5 Instant |
| "think", "analyze", "reason" | Kimi K2.5 Thinking |
| Image attached | Kimi K2.5 Vision |
| "agent swarm", "parallel agents" | Kimi K2.5 Swarm |
| "search", "look up", "find" | Gemini Regular |
| "deep research", "investigate" | Gemini Deep Research |
| "search X", "Twitter" | Grok Regular |
| "deep research on X" | Grok Deep (custom agentic) |
| YouTube URL | Gemini |
| "code", "implement", "fix bug" | Claude Opus 4.5 |

## Implementation Order

Follow this EXACT order:

### Phase 1: Foundation
1. Create directory structure
2. Create `docker-compose.yml` (single service)
3. Create `Dockerfile`
4. Create `requirements.txt`
5. Create `.env.example`
6. Create `app/config.py`
7. Create `app/main.py` (FastAPI app)
8. Create `app/routers/health.py`
9. **TEST**: `docker-compose up`, verify `/health` returns OK

### Phase 2: LLM Clients
10. Create `app/llm/base.py` (abstract interface)
11. Create `app/llm/kimi.py` (Instant, Thinking, Vision, Swarm)
12. Create `app/llm/gemini.py` (Regular, Deep Research)
13. Create `app/llm/grok.py` (Regular only)
14. Create `app/llm/claude.py`
15. **TEST**: Each client can make API calls

### Phase 3: Router (LangGraph Orchestration)
16. Create `app/orchestration/` package (state, router, llm_node, tool_node, memory_node, skill_detector, graph)
17. Create `app/core/cost_tracker.py`
18. Create `app/core/security.py`
19. Create `app/routers/chat.py`
20. **TEST**: Messages route to correct models, tool suggestions appear for browser/aider

### Phase 4: Grok Deep Research
21. Create `app/llm/grok_deep.py` (custom agentic layer)
22. **TEST**: "deep research on X about AI" triggers multi-search

### Phase 5: Memory
23. Create `app/memory/mem0_manager.py`
24. Integrate memory into chat flow
25. **TEST**: Memories persist across restarts

### Phase 6: Browser Control
26. Create `app/tools/browser.py`
27. Add confirmation flow
28. **TEST**: Browser tasks require confirmation

### Phase 7: Self-Coding
29. Create `app/tools/aider.py`
30. Add staging branch workflow
31. **TEST**: Changes go to staging, can approve/reject/rollback

### Phase 8: Telegram
32. Create `app/integrations/telegram_bot.py`
33. Create `app/routers/telegram.py` (webhook)
34. **TEST**: Full conversation via Telegram

### Phase 9: Web UI
35. Create `app/templates/index.html`
36. **TEST**: Full conversation via browser

### Phase 10: Polish
37. Error handling throughout
38. Logging
39. README.md with final instructions

## File Structure

```
dash/
├── docker-compose.yml
├── Dockerfile
├── .env.example
├── requirements.txt
├── README.md
├── CLAUDE.md (this file)
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   │
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── chat.py
│   │   ├── health.py
│   │   └── telegram.py
│   │
│   ├── orchestration/
│   │   ├── __init__.py
│   │   ├── state.py          # DASHState TypedDict
│   │   ├── router.py         # LLM routing (keyword → model)
│   │   ├── llm_node.py       # LLM execution + fallback
│   │   ├── tool_node.py      # Tool confirmation (browser/aider)
│   │   ├── memory_node.py    # Memory storage
│   │   ├── skill_detector.py # Regex-based tool detection
│   │   └── graph.py          # StateGraph wiring + make_initial_state
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── security.py
│   │   └── cost_tracker.py
│   │
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── kimi.py
│   │   ├── gemini.py
│   │   ├── grok.py
│   │   ├── grok_deep.py
│   │   └── claude.py
│   │
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── browser.py
│   │   └── aider.py
│   │
│   ├── memory/
│   │   ├── __init__.py
│   │   └── mem0_manager.py
│   │
│   ├── integrations/
│   │   ├── __init__.py
│   │   └── telegram_bot.py
│   │
│   └── templates/
│       └── index.html
│
└── data/                    # Docker volume
    ├── qdrant/
    ├── aider/
    └── logs/
```

## API Keys Required

```env
# Required
KIMI_API_KEY=           # From platform.moonshot.ai
ANTHROPIC_API_KEY=      # From console.anthropic.com
GOOGLE_API_KEY=         # From aistudio.google.com
GROK_API_KEY=           # From console.x.ai

# Optional
TAVILY_API_KEY=         # For enhanced web search

# Telegram
TELEGRAM_BOT_TOKEN=     # From @BotFather
TELEGRAM_ALLOWED_USER_IDS=123456789  # Comma-separated

# Security
DASH_API_TOKEN=         # Random string for API auth
```

## Key Implementation Notes

### Kimi K2.5 API
- Base URL: `https://api.moonshot.ai/v1`
- Models: `kimi-k2.5-instant`, `kimi-k2.5-thinking`, `kimi-k2.5`, `kimi-k2.5-swarm`
- OpenAI-compatible format

### Grok Deep Research (Custom)
This is the ONLY component we build from scratch. It orchestrates multiple Grok API calls:
1. Generate search angles
2. Run parallel searches
3. Extract key profiles
4. Follow threads
5. Synthesize findings

### Memory (Embedded Qdrant)
Use Qdrant in embedded mode (no separate container):
```python
Memory.from_config({
    "vector_store": {
        "provider": "qdrant",
        "config": {"path": "/data/qdrant"}
    }
})
```

### Self-Coding Safety
ALL code changes MUST:
1. Go to a staging branch first
2. Show diff to user
3. Require explicit approval
4. Support one-command rollback

### Security
- Telegram: Only respond to allowlisted user IDs
- Web API: Require DASH_API_TOKEN header
- All outputs: Run through secret redaction filter
- Browser/file ops: Require user confirmation

## Testing Each Component

After implementing each phase, test:

```bash
# Health check
curl http://localhost:8080/health

# Chat (default routing)
curl -X POST http://localhost:8080/api/chat \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello"}'

# Chat (specific routing)
curl -X POST http://localhost:8080/api/chat \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message": "deep research on AI agents"}'
```

## When Stuck

1. Check `docker logs dash`
2. Verify all API keys in `.env`
3. Test LLM clients independently
4. Check Qdrant data directory permissions

## Success Criteria

The implementation is complete when:
- [ ] One-command install works
- [ ] All routing rules function correctly
- [ ] Memory persists across restarts
- [ ] Telegram bot responds to allowed users
- [ ] Web UI works
- [ ] Browser tasks require confirmation
- [ ] Self-coding has staging/approve/rollback
- [ ] Costs are tracked and displayed
