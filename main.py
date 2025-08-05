"""
FastAPI server for Google ADK Multi-Agent System
Handles addition, capitalization, and weather agents
"""

import os
import asyncio
import logging
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
import uvicorn
import threading
import time

from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.adk.agents import LlmAgent as Agent
from google.genai import types

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment configuration
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "1"
os.environ["GOOGLE_CLOUD_PROJECT"] = "techolution-agentspace"
os.environ["GOOGLE_CLOUD_LOCATION"] = "us-central1"

# Tool functions
def add_numbers(a: float, b: float) -> str:
    """Return the sum of two numbers as a string."""
    return str(a + b)

def capitalize_text(text: str) -> str:
    """Capitalize the given text."""
    return text.upper()

def get_weather(city: str) -> dict:
    """Get weather information for a specified city (mock implementation)."""
    # Mock weather data - in production, you'd call a real weather API
    weather_data = {
        "new york": {"temperature": "22°C", "condition": "Sunny", "humidity": "65%"},
        "london": {"temperature": "15°C", "condition": "Cloudy", "humidity": "78%"},
        "tokyo": {"temperature": "25°C", "condition": "Partly cloudy", "humidity": "70%"},
        "mumbai": {"temperature": "32°C", "condition": "Hot and humid", "humidity": "85%"},
        "hyderabad": {"temperature": "28°C", "condition": "Clear", "humidity": "60%"},
        "bangalore": {"temperature": "24°C", "condition": "Pleasant", "humidity": "55%"},
    }
    
    city_lower = city.lower()
    if city_lower in weather_data:
        data = weather_data[city_lower]
        return {
            "status": "success",
            "city": city.title(),
            "temperature": data["temperature"],
            "condition": data["condition"],
            "humidity": data["humidity"],
            "report": f"Weather in {city.title()}: {data['temperature']}, {data['condition']}, Humidity: {data['humidity']}"
        }
    else:
        return {
            "status": "error",
            "error_message": f"Sorry, I don't have weather information for {city}. Try cities like New York, London, Tokyo, Mumbai, Hyderabad, or Bangalore."
        }

# Create agents
logger.info("Creating ADK agents...")

addition_agent = Agent(
    name="addition_agent",
    model="gemini-2.0-flash-001",        
    description="Adds two numbers using add_numbers tool.",
    instruction="When given two numbers, call add_numbers(a, b) and return the sum.",
    tools=[add_numbers]
)

capitalizer_agent = Agent(
    name="capitalizer_agent",
    model="gemini-2.0-flash-001",
    description="Capitalizes text using capitalize_text tool.",
    instruction="When given text to capitalize, use the capitalize_text tool to convert it to uppercase.",
    tools=[capitalize_text]
)

weather_agent = Agent(
    name="weather_agent",
    model="gemini-2.0-flash-001",
    description="Provides weather information for cities using get_weather tool.",
    instruction="When asked about weather in a city, use the get_weather tool to get weather information and provide a friendly response.",
    tools=[get_weather]
)

logger.info("ADK agents created successfully")

# Global state management
class AgentManager:
    def __init__(self):
        self.session_service: Optional[InMemorySessionService] = None
        self.addition_runner: Optional[Runner] = None
        self.capitalizer_runner: Optional[Runner] = None
        self.weather_runner: Optional[Runner] = None
        self.initialized = False
        self.app_name = "multi_agent_app"
        self.user_id = "api_user"
        self.session_id = "api_session"
        self._lock = threading.Lock()
    
    async def initialize(self):
        """Initialize all agents and session service"""
        with self._lock:
            if self.initialized:
                return
            
            try:
                logger.info("Initializing session service...")
                self.session_service = InMemorySessionService()
                
                logger.info("Creating session...")
                await self.session_service.create_session(
                    app_name=self.app_name,
                    user_id=self.user_id,
                    session_id=self.session_id
                )
                
                logger.info("Creating runners...")
                self.addition_runner = Runner(
                    agent=addition_agent,
                    app_name=self.app_name,
                    session_service=self.session_service
                )
                
                self.capitalizer_runner = Runner(
                    agent=capitalizer_agent,
                    app_name=self.app_name,
                    session_service=self.session_service
                )
                
                self.weather_runner = Runner(
                    agent=weather_agent,
                    app_name=self.app_name,
                    session_service=self.session_service
                )
                
                self.initialized = True
                logger.info("All agents initialized successfully!")
                
            except Exception as e:
                logger.error(f"Failed to initialize agents: {e}")
                raise
    
    def is_ready(self) -> bool:
        """Check if all agents are ready"""
        return (self.initialized and 
                self.session_service is not None and
                self.addition_runner is not None and
                self.capitalizer_runner is not None and
                self.weather_runner is not None)
    
    def run_agent(self, runner, prompt: str, user_id: str = None, session_id: str = None) -> str:
        """Run any agent with a given prompt"""
        if not self.is_ready():
            raise HTTPException(status_code=503, detail="Agents are still initializing. Please wait and try again.")
        
        if runner is None:
            raise HTTPException(status_code=503, detail="Specific agent runner not available.")
        
        try:
            user_id = user_id or self.user_id
            session_id = session_id or self.session_id
            
            content = types.Content(role="user", parts=[types.Part(text=prompt)])
            
            for event in runner.run(user_id=user_id, session_id=session_id, new_message=content):
                if event.is_final_response() and event.content and event.content.parts:
                    return event.content.parts[0].text
            
            return "No response received from agent."
        
        except Exception as e:
            logger.error(f"Agent execution failed: {e}")
            raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")

# Global agent manager instance
agent_manager = AgentManager()

# Lifespan management
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown"""
    try:
        logger.info("Starting application initialization...")
        await agent_manager.initialize()
        logger.info("Application initialization complete!")
        yield
    except Exception as e:
        logger.error(f"Failed to initialize application: {e}")
        raise
    finally:
        logger.info("Application shutting down...")

# Create FastAPI app
app = FastAPI(
    title="ADK Multi-Agent API",
    description="REST API wrapper for Google ADK Multi-Agent System (Addition, Capitalizer, Weather)",
    version="1.0.0",
    lifespan=lifespan
)

# Request/Response models
class AdditionRequest(BaseModel):
    prompt: str
    user_id: str = "api_user"
    session_id: str = "api_session"

class AdditionResponse(BaseModel):
    result: str
    success: bool
    error: str = None

class SimpleAddRequest(BaseModel):
    a: float
    b: float

class CapitalizeRequest(BaseModel):
    text: str
    user_id: str = "api_user"
    session_id: str = "api_session"

class WeatherRequest(BaseModel):
    city: str
    user_id: str = "api_user"
    session_id: str = "api_session"

class GeneralResponse(BaseModel):
    result: str
    success: bool
    error: str = None

# API Endpoints
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "ADK Multi-Agent API is running",
        "available_agents": ["addition_agent", "capitalizer_agent", "weather_agent"],
        "model": "gemini-2.0-flash-001",
        "ready": agent_manager.is_ready()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "ready" if agent_manager.is_ready() else "initializing",
        "agents_initialized": {
            "addition": agent_manager.addition_runner is not None,
            "capitalizer": agent_manager.capitalizer_runner is not None,
            "weather": agent_manager.weather_runner is not None
        },
        "session_service": agent_manager.session_service is not None,
        "ready": agent_manager.is_ready()
    }

# Addition endpoints
@app.post("/add", response_model=AdditionResponse)
async def add_with_prompt(request: AdditionRequest):
    """
    Add numbers using natural language prompt
    
    Example prompts:
    - "Add 14 and 23"
    - "What is 15 plus 27?"
    - "Calculate 100 + 200"
    """
    try:
        result = agent_manager.run_agent(
            agent_manager.addition_runner, 
            request.prompt, 
            request.user_id, 
            request.session_id
        )
        return AdditionResponse(result=result, success=True)
    
    except HTTPException:
        raise
    except Exception as e:
        return AdditionResponse(
            result="", 
            success=False, 
            error=str(e)
        )

@app.post("/add-simple", response_model=AdditionResponse)
async def add_simple(request: SimpleAddRequest):
    """
    Simple addition endpoint with direct number inputs
    """
    try:
        prompt = f"Add {request.a} and {request.b}"
        result = agent_manager.run_agent(agent_manager.addition_runner, prompt)
        return AdditionResponse(result=result, success=True)
    
    except HTTPException:
        raise
    except Exception as e:
        return AdditionResponse(
            result="", 
            success=False, 
            error=str(e)
        )

# Capitalizer endpoints
@app.post("/capitalize", response_model=GeneralResponse)
async def capitalize_text_endpoint(request: CapitalizeRequest):
    """
    Capitalize text using the capitalizer agent
    
    Example:
    - "hello world" -> "HELLO WORLD"
    - "make this uppercase" -> "MAKE THIS UPPERCASE"
    """
    try:
        prompt = f"Please capitalize this text: {request.text}"
        result = agent_manager.run_agent(
            agent_manager.capitalizer_runner, 
            prompt, 
            request.user_id, 
            request.session_id
        )
        return GeneralResponse(result=result, success=True)
    
    except HTTPException:
        raise
    except Exception as e:
        return GeneralResponse(
            result="", 
            success=False, 
            error=str(e)
        )

# Weather endpoints
@app.post("/weather", response_model=GeneralResponse)
async def get_weather_endpoint(request: WeatherRequest):
    """
    Get weather information for a city
    
    Supported cities: New York, London, Tokyo, Mumbai, Hyderabad, Bangalore
    """
    try:
        prompt = f"What's the weather like in {request.city}?"
        result = agent_manager.run_agent(
            agent_manager.weather_runner, 
            prompt, 
            request.user_id, 
            request.session_id
        )
        return GeneralResponse(result=result, success=True)
    
    except HTTPException:
        raise
    except Exception as e:
        return GeneralResponse(
            result="", 
            success=False, 
            error=str(e)
        )

@app.get("/weather/{city}")
async def get_weather_simple(city: str):
    """
    Simple GET endpoint for weather information
    """
    try:
        prompt = f"What's the weather like in {city}?"
        result = agent_manager.run_agent(agent_manager.weather_runner, prompt)
        return {"city": city, "weather": result, "success": True}
    
    except HTTPException:
        raise
    except Exception as e:
        return {"city": city, "weather": "", "success": False, "error": str(e)}

# Query endpoints
@app.post("/query/addition")
async def addition_query(request: AdditionRequest):
    """
    General query endpoint for addition agent
    """
    try:
        result = agent_manager.run_agent(
            agent_manager.addition_runner, 
            request.prompt, 
            request.user_id, 
            request.session_id
        )
        return {"response": result, "success": True}
    
    except HTTPException:
        raise
    except Exception as e:
        return {"response": "", "success": False, "error": str(e)}

@app.post("/query/capitalizer")
async def capitalizer_query(request: CapitalizeRequest):
    """
    General query endpoint for capitalizer agent
    """
    try:
        result = agent_manager.run_agent(
            agent_manager.capitalizer_runner, 
            request.text, 
            request.user_id, 
            request.session_id
        )
        return {"response": result, "success": True}
    
    except HTTPException:
        raise
    except Exception as e:
        return {"response": "", "success": False, "error": str(e)}

@app.post("/query/weather")
async def weather_query(request: WeatherRequest):
    """
    General query endpoint for weather agent
    """
    try:
        prompt = f"Tell me about the weather in {request.city}"
        result = agent_manager.run_agent(
            agent_manager.weather_runner, 
            prompt, 
            request.user_id, 
            request.session_id
        )
        return {"response": result, "success": True}
    
    except HTTPException:
        raise
    except Exception as e:
        return {"response": "", "success": False, "error": str(e)}

# Agent information endpoints
@app.get("/agents")
async def get_all_agents_info():
    """Get information about all available agents"""
    return {
        "agents": [
            {
                "name": addition_agent.name,
                "description": addition_agent.description,
                "instruction": addition_agent.instruction,
                "tools": ["add_numbers"],
                "endpoints": ["/add", "/add-simple", "/query/addition"]
            },
            {
                "name": capitalizer_agent.name,
                "description": capitalizer_agent.description,
                "instruction": capitalizer_agent.instruction,
                "tools": ["capitalize_text"],
                "endpoints": ["/capitalize", "/query/capitalizer"]
            },
            {
                "name": weather_agent.name,
                "description": weather_agent.description,
                "instruction": weather_agent.instruction,
                "tools": ["get_weather"],
                "endpoints": ["/weather", "/weather/{city}", "/query/weather"]
            }
        ],
        "model": "gemini-2.0-flash-001",
        "ready": agent_manager.is_ready()
    }

@app.get("/agent/{agent_name}")
async def get_agent_info(agent_name: str):
    """Get information about a specific agent"""
    agents = {
        "addition_agent": {
            "name": addition_agent.name,
            "description": addition_agent.description,
            "instruction": addition_agent.instruction,
            "tools": ["add_numbers"],
            "endpoints": ["/add", "/add-simple", "/query/addition"]
        },
        "capitalizer_agent": {
            "name": capitalizer_agent.name,
            "description": capitalizer_agent.description,
            "instruction": capitalizer_agent.instruction,
            "tools": ["capitalize_text"],
            "endpoints": ["/capitalize", "/query/capitalizer"]
        },
        "weather_agent": {
            "name": weather_agent.name,
            "description": weather_agent.description,
            "instruction": weather_agent.instruction,
            "tools": ["get_weather"],
            "endpoints": ["/weather", "/weather/{city}", "/query/weather"]
        }
    }
    
    if agent_name not in agents:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found")
    
    return agents[agent_name]

# Session management endpoints
@app.post("/sessions/new")
async def create_new_session(user_id: str = "new_user"):
    """Create a new session for a user"""
    try:
        if not agent_manager.is_ready():
            raise HTTPException(status_code=503, detail="Service not ready")
        
        import uuid
        new_session_id = f"session_{uuid.uuid4().hex[:8]}"
        
        await agent_manager.session_service.create_session(
            app_name=agent_manager.app_name,
            user_id=user_id,
            session_id=new_session_id
        )
        
        return {
            "user_id": user_id,
            "session_id": new_session_id,
            "message": "New session created successfully"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create session: {str(e)}")

# Wait for ready endpoint (useful for health checks)
@app.get("/wait-for-ready")
async def wait_for_ready(timeout: int = 30):
    """Wait for the service to be ready"""
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        if agent_manager.is_ready():
            return {"status": "ready", "message": "Service is ready"}
        await asyncio.sleep(1)
    
    raise HTTPException(status_code=503, detail="Service not ready within timeout")

if __name__ == "__main__":
    logger.info("Starting ADK Multi-Agent API Server...")
    
    # Run the server
    uvicorn.run(
        "main:app",  # Assuming this file is named main.py
        host="0.0.0.0",
        port=8000,
        reload=False,  # Disabled for stability
        log_level="info"
    )


