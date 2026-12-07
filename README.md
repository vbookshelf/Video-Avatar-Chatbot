# Video Avatar Chatbot - Concept
A working proof of concept for a video generated avatar chatbot.

- Runs in the browser.
- User sends a message.
- A text model generates a text response.
- The text response is sent to a video generation model along with a photo of the avatar. The video model is asked to create a video of the avatar speaking the text response.
- The generated video is shown to the user.

Currently video generation costs are high and a model can take approx. 30 seconds to generate a video. However, as technology gets better a setup like this should become viable.

<br>

<img src="images/image1.png" alt="App screenshot" height="500">


# How to run this app
- This is a simple Flask app.
- Uses the OpenRouter API.
- Ensure the the uv package manager is installed.
- Download the project folder and unzip.
- Add your OpenRouter API key to the ```my-api-keys.env.txt``` file.
- Change the file name from ```my-api-keys.env.txt``` to ```my-api-keys.env```
- Terminal: cd into the ```Video-Avatar-Chatbot-v1.0``` folder.
- Terminal: ```uv run app.py```
- The app will open in your browser.

### Notes
- Text model: qwen/qwen3.5-flash-02-23, Price: $0.065/$0.26per 1M
- Video generation model: x-ai/grok-imagine-video-1.5-lite, Price: from $0.02/second
- When the avatar is not speaking, a looping video is played to simulate liveness.

<br>

## Revision history

Version 1.0<br>
7-Dec-2026<br>
First release.
