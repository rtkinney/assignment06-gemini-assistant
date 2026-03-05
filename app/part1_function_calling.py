import os
from google import genai
from google.genai import types

# Use whichever env var you kept
API_KEY = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY)

def get_meeting_room_availability(day: str):
    availability = {
        "monday": ["2:00 PM", "4:00 PM"],
        "tuesday": ["10:00 AM"],
        "wednesday": [],
        "thursday": ["1:00 PM", "3:30 PM"],
        "friday": ["9:00 AM", "11:00 AM"],
        "saturday": [],
        "sunday": [],
    }
    return {"day": day, "available_times": availability.get(day.lower(), [])}

tools = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_meeting_room_availability",
                description="Returns available meeting room times for a given day of the week.",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "day": types.Schema(type="STRING", description="Day of the week, e.g. Thursday")
                    },
                    required=["day"],
                ),
            )
        ]
    )
]

MODEL = "gemini-2.5-flash"

def main():
    prompt = "Can you check meeting room availability for Thursday and recommend the best time?"

    resp1 = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(tools=tools),
    )

    tool_call = None
    for part in resp1.candidates[0].content.parts:
        if part.function_call:
            tool_call = part.function_call
            break

    if not tool_call:
        print("Model did not call the tool. Output:\n")
        print(resp1.text)
        return

    fn_name = tool_call.name
    args = tool_call.args or {}

    if fn_name == "get_meeting_room_availability":
        result = get_meeting_room_availability(**args)
    else:
        result = {"error": f"Unknown tool: {fn_name}"}

    # Send tool result back
    resp2 = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Content(role="user", parts=[types.Part(text=prompt)]),
            types.Content(role="model", parts=[types.Part(function_call=tool_call)]),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=fn_name,
                            response=result,
                        )
                    )
                ],
            ),
        ],
        config=types.GenerateContentConfig(tools=tools),
    )

    print("\n--- Tool call details ---")
    print("Function:", fn_name)
    print("Args:", args)
    print("Tool result:", result)

    print("\n--- Final user-friendly answer ---")
    print(resp2.text)

if __name__ == "__main__":
    main()