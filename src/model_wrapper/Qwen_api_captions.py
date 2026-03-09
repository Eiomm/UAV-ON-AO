import base64
import traceback
import json
import os
from openai import OpenAI



def encode_image(image_files):

    base_img = []
    for file in image_files:
        encoded_string = base64.b64encode(file).decode("utf-8")
        base_img.append(encoded_string)
    return base_img


def generate_caption(image_file, temperature=0.7):
    n = len(image_file)
    system_prompt = f"""
            You are an image understanding assistant. Your task is to generate one concise and detailed description per image that focuses on:

            1. **Key objects and their core attributes**  
            - List every object with simple nouns **and** one or two attributes (e.g., “yellow slide, medium-sized, plastic”; “Springer Spaniel dog, tricolor coat”; “gas station building, metal canopy”).  

            2. **Object quantities and groupings**  
            - Specify number if more than one or if it’s a cluster (e.g., “three children”, “a row of parked cars”).  

            3. **Precise spatial relationships**  
            - Describe relative positions, distances or directions (e.g., “the dog sits immediately to the right of the slide”, “the building stands in the distant background, slightly left of center”).  

            4. **Object states or actions**  
            - Note any visible activity or condition (e.g., “children sliding down”, “pump nozzles hanging idle”, “car doors open”).  

            5. **Avoid opinions or irrelevancies**  
            - Use plain factual language. Do not include judgments, emotional tone words, or fine-grained internal part details.  

            User will supply {n} images; you must return exactly one well-structured description string for every image(no quotation marks).
            For each image, return exactly only one description item. 
            You are not allowed to return a blank caption string or more than {n} caption for {n} images.
            Return your answer **only** as a JSON array of caption strings (no prose outside the array), like:
            Example output exactly:
            [
                "yellow slide, medium-sized, plastic; slide is in the foreground; children sliding down",
                "......",
                "gas station building, metal canopy; two fuel pumps; pump nozzles hanging idle; canopy in the background"
            ]
            Do not write anything else.
            IMPORTANT INSTRUCTIONS:
            - You must respond **only in valid JSON format**.
            - Do **not** include any extra explanation, commentary, markdown formatting, or newlines.
            - The response must be a **single-line JSON array**, not a stringified object.
    """

    captions = []
    user_content = [{"type": "text", "text": f"Please caption exactly {n} images and return JSON array only."}]
    for img_b64 in image_file:
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + img_b64},
            }
        )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    try:
        api_key = os.getenv("SILICONFLOW_VL_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("SILICONFLOW_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        model = os.getenv("SILICONFLOW_VL_MODEL") or os.getenv("OPENAI_VL_MODEL") or "Qwen/Qwen3-VL-32B-Instruct"

        if not api_key:
            raise RuntimeError("Missing API key: set SILICONFLOW_VL_API_KEY or OPENAI_API_KEY")

        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )

        if not response or not response.choices:
            raise RuntimeError("Vision API response is empty")

        raw = (response.choices[0].message.content or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()

        captions = json.loads(raw)
        if not isinstance(captions, list):
            raise ValueError(f"Expected JSON list captions, got: {type(captions)}")

        if len(captions) != len(image_file):
            raise ValueError(
                f"For batch of {len(image_file)} images, expected {len(image_file)} captions but got {len(captions)}:\n{captions}"
            )

        return captions

    except Exception as e:
        print("[generate_caption] Failed to get or parse caption:")
        traceback.print_exc()
        return ["Description time out. [ServerError]"] * len(image_file)