import React, { useState } from "react";

function App() {
  const [message, setMessage] = useState("");
  const [chat, setChat] = useState([]);

  const sendMessage = async () => {
    if (!message.trim()) return;

    const userMsg = { sender: "user", text: message };
    setChat([...chat, userMsg]);

    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, student_id: "student1" }),
    });

    const data = await res.json();
    const botMsg = { sender: "bot", text: data.reply };
    setChat((prev) => [...prev, botMsg]);
    setMessage("");
  };

  return (
    <div style={{ padding: "2rem", maxWidth: "600px", margin: "auto" }}>
      <h2>🤖 Math Tutor Chatbot</h2>
      <div style={{ border: "1px solid #ddd", padding: "1rem", minHeight: "300px" }}>
        {chat.map((msg, i) => (
          <p key={i} style={{ color: msg.sender === "user" ? "blue" : "green" }}>
            <strong>{msg.sender === "user" ? "You" : "Bot"}:</strong> {msg.text}
          </p>
        ))}
      </div>

      <input
        type="text"
        value={message}
        onChange={(e) => setMessage(e.target.value)}
        placeholder="Type your question..."
        style={{ width: "80%", padding: "8px" }}
      />
      <button onClick={sendMessage} style={{ padding: "8px 12px", marginLeft: "8px" }}>
        Send
      </button>
    </div>
  );
}

export default App;
