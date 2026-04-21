from fastapi import FastAPI, Request, HTTPException, Response, Cookie
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse
from pydantic import BaseModel
import time
import os
import uuid

app = FastAPI()

# In-memory storage
device_status = {
    "rpi5_01": {
        "status": "offline",
        "last_seen": 0,
        "name": "Raspberry Pi 5 - Primary",
        "lat": 0.0,
        "lon": 0.0,
        "speed": 0.0
    }
}

users = {} # username -> {password, name, address, device_name, is_purchased}
sessions = {} # session_id -> username

class RegisterRequest(BaseModel):
    username: str
    password: str
    name: str
    address: str
    device_name: str

class LoginRequest(BaseModel):
    username: str
    password: str

class PingRequest(BaseModel):
    device_id: str
    lat: float = 0.0
    lon: float = 0.0
    speed: float = 0.0

class DeviceOfflineRequest(BaseModel):
    device_id: str

class PurchaseRequest(BaseModel):
    ocr_api_key: str
    gemini_api_key: str

# Serve the website directory
WEBSITE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "website")
app.mount("/static", StaticFiles(directory=WEBSITE_DIR), name="static")

# Helper to get current user
def get_user_from_session(session_id: str):
    if session_id in sessions:
        username = sessions[session_id]
        return users.get(username)
    return None

@app.get("/", response_class=HTMLResponse)
async def get_home():
    return FileResponse(os.path.join(WEBSITE_DIR, "home.html"))

@app.get("/login", response_class=HTMLResponse)
async def get_login():
    return FileResponse(os.path.join(WEBSITE_DIR, "login.html"))

@app.get("/register", response_class=HTMLResponse)
async def get_register():
    return FileResponse(os.path.join(WEBSITE_DIR, "register.html"))

@app.get("/admin", response_class=HTMLResponse)
async def get_admin():
    return FileResponse(os.path.join(WEBSITE_DIR, "admindashboard.html"))

@app.get("/blog.html", response_class=HTMLResponse)
async def get_blog_page():
    return FileResponse(os.path.join(WEBSITE_DIR, "blog.html"))

@app.get("/about.html", response_class=HTMLResponse)
async def get_about_page():
    return FileResponse(os.path.join(WEBSITE_DIR, "about.html"))

@app.get("/contact.html", response_class=HTMLResponse)
async def get_contact_page():
    return FileResponse(os.path.join(WEBSITE_DIR, "contact.html"))

@app.get("/user", response_class=HTMLResponse)
async def get_user_interface(session_id: str = Cookie(None)):
    user = get_user_from_session(session_id)
    if not user:
        return RedirectResponse(url="/login")
    return FileResponse(os.path.join(WEBSITE_DIR, "userinterface.html"))

# --- Auth APIs ---

@app.post("/api/auth/register")
async def register(reg: RegisterRequest):
    if reg.username in users:
        raise HTTPException(status_code=400, detail="Username already exists")
    
    users[reg.username] = {
        "username": reg.username,
        "password": reg.password,
        "name": reg.name,
        "address": reg.address,
        "device_name": reg.device_name,
        "is_purchased": False
    }
    return {"status": "success", "message": "Registered successfully"}

@app.post("/api/auth/login")
async def login(response: Response, log: LoginRequest):
    user = users.get(log.username)
    if not user or user["password"] != log.password:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    session_id = str(uuid.uuid4())
    sessions[session_id] = log.username
    response.set_cookie(key="session_id", value=session_id)
    return {"status": "success", "message": "Logged in"}

@app.get("/api/auth/me")
async def get_me(session_id: str = Cookie(None)):
    user = get_user_from_session(session_id)
    if not user:
        raise HTTPException(status_code=401, detail="Not logged in")
    return {k: v for k, v in user.items() if k != "password"}

@app.post("/api/purchase/confirm")
async def purchase_confirm(req: PurchaseRequest, session_id: str = Cookie(None)):
    if session_id not in sessions:
        raise HTTPException(status_code=401, detail="Not logged in")
    
    username = sessions[session_id]
    users[username]["is_purchased"] = True
    users[username]["ocr_api_key"] = req.ocr_api_key
    users[username]["gemini_api_key"] = req.gemini_api_key
    return {"status": "success", "message": "Purchase confirmed"}

# --- Device APIs ---

@app.post("/api/device/ping")
async def device_ping(ping: PingRequest):
    device_id = ping.device_id
    if device_id in device_status:
        device_status[device_id]["status"] = "online"
        device_status[device_id]["last_seen"] = time.time()
        device_status[device_id]["lat"] = ping.lat
        device_status[device_id]["lon"] = ping.lon
        device_status[device_id]["speed"] = ping.speed
        return {"status": "success", "message": "Ping received"}
    return {"status": "error", "message": "Device not found"}

@app.post("/api/device/offline")
async def device_offline(req: DeviceOfflineRequest):
    device_id = req.device_id
    if device_id in device_status:
        device_status[device_id]["status"] = "offline"
        device_status[device_id]["last_seen"] = time.time()
        return {"status": "success", "message": "Device marked offline"}
    return {"status": "error", "message": "Device not found"}

@app.get("/api/device/status")
async def get_device_status():
    current_time = time.time()
    for dev_id, info in device_status.items():
        if current_time - info["last_seen"] > 60:
            info["status"] = "offline"
    return device_status

@app.get("/api/device/config")
async def get_device_config(device_id: str):
    # Find the user who owns this device
    for username, user_info in users.items():
        if user_info.get("device_name") == device_id or device_id in user_info.get("device_name", ""):
            # Check if they have an active subscription
            if user_info.get("is_purchased"):
                return {
                    "status": "success",
                    "ocr_api_key": user_info.get("ocr_api_key", ""),
                    "gemini_api_key": user_info.get("gemini_api_key", "")
                }
    
    # If no active subscription or user found, return error
    return {"status": "error", "message": "Device not registered or no active subscription"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
