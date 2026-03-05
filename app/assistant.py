import os, json, uuid, datetime
from pathlib import Path
from typing import Any, Dict

from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

APP_DIR = Path(__file__).parent
TASKS_FILE = APP_DIR / "tasks.json"
OUTPUTS_DIR = APP_DIR / "outputs"

API_KEY = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY)

# ----------------- Task storage helpers -----------------
def _load() -> Dict[str, Any]:
    if not TASKS_FILE.exists():
        return {"tasks": []}
    return json.loads(TASKS_FILE.read_text())

def _save(data: Dict[str, Any]) -> None:
    TASKS_FILE.write_text(json.dumps(data, indent=2))

# ----------------- Tools (>= 5) -----------------
def add_task(title: str, due_date: str) -> Dict[str, Any]:
    data = _load()
    task = {"id": str(uuid.uuid4())[:8], "title": title, "due_date": due_date}
    data["tasks"].append(task)
    _save(data)
    return {"status": "added", "task": task}

def list_tasks() -> Dict[str, Any]:
    data = _load()
    return {"count": len(data["tasks"]), "tasks": data["tasks"]}

def remove_task(task_id: str) -> Dict[str, Any]:
    data = _load()
    before = len(data["tasks"])
    data["tasks"] = [t for t in data["tasks"] if t["id"] != task_id]
    _save(data)
    return {"status": "removed" if len(data["tasks"]) < before else "not_found", "task_id": task_id}

def get_current_time() -> Dict[str, Any]:
    return {"local_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

def generate_study_plan(topic: str, hours: int) -> Dict[str, Any]:
    hours = max(1, int(hours))
    a = max(1, hours // 3)
    b = max(1, hours // 3)
    c = max(1, hours - a - b)
    return {
        "topic": topic,
        "hours": hours,
        "plan": [
            f"{a}h: Learn core concepts + take notes on {topic}",
            f"{b}h: Practice problems on {topic}",
            f"{c}h: Review mistakes + make a mini cheat sheet",
        ],
    }

def generate_study_poster(topic: str) -> Dict[str, Any]:
    OUTPUTS_DIR.mkdir(exist_ok=True)
    out_path = OUTPUTS_DIR / f"poster_{topic.replace(' ', '_')}.png"

    img = Image.new("RGB", (900, 500), (245, 245, 245))
    d = ImageDraw.Draw(img)

    try:
        font_title = ImageFont.truetype("DejaVuSans.ttf", 44)
        font_body = ImageFont.truetype("DejaVuSans.ttf", 26)
    except:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()

    d.text((40, 40), "Study Poster", font=font_title, fill=(0, 0, 0))
    d.text((40, 110), f"Topic: {topic}", font=font_body, fill=(20, 20, 20))
    tips = [
        "1) Do 3 practice problems",
        "2) Write 5 key formulas",
        "3) Teach it out loud (2 minutes)",
        "4) Make 10 flashcards",
    ]
    y = 170
    for t in tips:
        d.text((60, y), t, font=font_body, fill=(30, 30, 30))
        y += 55

    img.save(out_path)
    return {"status": "created", "file": str(out_path)}

# ----------------- Gemini tool declarations -----------------
tools = [
    types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name="add_task",
            description="Add a task with a title and due date (YYYY-MM-DD).",
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "title": types.Schema(type="STRING"),
                    "due_date": types.Schema(type="STRING"),
                },
                required=["title", "due_date"],
            ),
        ),
        types.FunctionDeclaration(
            name="list_tasks",
            description="List all saved tasks.",
            parameters=types.Schema(type="OBJECT", properties={}),
        ),
        types.FunctionDeclaration(
            name="remove_task",
            description="Remove a task by id.",
            parameters=types.Schema(
                type="OBJECT",
                properties={"task_id": types.Schema(type="STRING")},
                required=["task_id"],
            ),
        ),
        types.FunctionDeclaration(
            name="get_current_time",
            description="Get the current local time.",
            parameters=types.Schema(type="OBJECT", properties={}),
        ),
        types.FunctionDeclaration(
            name="generate_study_plan",
            description="Generate a study plan for a topic given number of hours.",
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "topic": types.Schema(type="STRING"),
                    "hours": types.Schema(type="INTEGER"),
                },
                required=["topic", "hours"],
            ),
        ),
        types.FunctionDeclaration(
            name="generate_study_poster",
            description="Create a PNG study poster image for a topic and save it to outputs/.",
            parameters=types.Schema(
                type="OBJECT",
                properties={"topic": types.Schema(type="STRING")},
                required=["topic"],
            ),
        ),
    ])
]

TOOL_MAP = {
    "add_task": add_task,
    "list_tasks": list_tasks,
    "remove_task": remove_task,
    "get_current_time": get_current_time,
    "generate_study_plan": generate_study_plan,
    "generate_study_poster": generate_study_poster,
}

MODEL = "gemini-2.5-flash"

def run_tool_chat(user_text: str) -> str:
    resp1 = client.models.generate_content(
        model=MODEL,
        contents=user_text,
        config=types.GenerateContentConfig(tools=tools),
    )

    tool_call = None
    for part in resp1.candidates[0].content.parts:
        if part.function_call:
            tool_call = part.function_call
            break

    if not tool_call:
        return resp1.text or ""

    fn_name = tool_call.name
    args = tool_call.args or {}
    fn = TOOL_MAP.get(fn_name)
    result = fn(**args) if fn else {"error": f"Unknown tool: {fn_name}"}

    resp2 = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Content(role="user", parts=[types.Part(text=user_text)]),
            types.Content(role="model", parts=[types.Part(function_call=tool_call)]),
            types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(name=fn_name, response=result))]),
        ],
        config=types.GenerateContentConfig(tools=tools),
    )
    return resp2.text or ""

def analyze_image(image_path: str, question: str) -> str:
    p = Path(image_path)
    if not p.exists():
        return f"File not found: {image_path}"

    img_bytes = p.read_bytes()
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"

    resp = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part(text=question),
            types.Part(inline_data=types.Blob(mime_type=mime, data=img_bytes)),
        ],
    )
    return resp.text or ""

def main():
    print("Gemini Personal Assistant")
    print("Commands:")
    print("  chat <message>")
    print("  image <path> <question>")
    print("  quit")

    while True:
        cmd = input("\nYou> ").strip()
        if cmd.lower() in ("quit", "exit"):
            break

        if cmd.startswith("chat "):
            print("\nAssistant>\n" + run_tool_chat(cmd[5:]))
        elif cmd.startswith("image "):
            parts = cmd.split(maxsplit=2)
            if len(parts) < 3:
                print("Usage: image <path> <question>")
            else:
                path, q = parts[1], parts[2]
                print("\nAssistant>\n" + analyze_image(path, q))
        else:
            print("Unknown command. Use: chat ... | image ... | quit")

if __name__ == "__main__":
    main()