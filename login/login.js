"use strict";

const form = document.querySelector("#login-form");
const username = document.querySelector("#username");
const password = document.querySelector("#password");
const feedback = document.querySelector("#feedback");
const reveal = document.querySelector("#reveal");
const overlay = document.querySelector("#overlay");
const boxes = document.querySelectorAll(".track");
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

function showBoxes() {
  const visible = overlay.getAttribute("aria-checked") === "true";
  if (window.gsap && !reduced.matches) {
    gsap.to(boxes, {
      opacity: visible ? 1 : 0,
      scale: visible ? 1 : 1.18,
      duration: visible ? 0.28 : 0.14,
      stagger: 0.045,
      ease: "power2.out",
      overwrite: true
    });
  } else {
    window.gsap?.killTweensOf(boxes);
    for (const box of boxes) {
      box.style.opacity = visible ? "1" : "0";
      box.style.transform = "none";
    }
  }
}

overlay.addEventListener("click", () => {
  overlay.setAttribute("aria-checked", String(overlay.getAttribute("aria-checked") !== "true"));
  showBoxes();
});
reduced.addEventListener("change", showBoxes);

function respond(element, keyframes) {
  if (window.Motion && !reduced.matches) {
    Motion.animate(element, keyframes, { duration: 0.2, ease: "easeOut" });
  }
}

reveal.addEventListener("click", () => {
  const show = password.type === "password";
  password.type = show ? "text" : "password";
  reveal.setAttribute("aria-label", show ? "Hide password" : "Show password");
  respond(reveal.querySelector("svg"), { scale: [0.8, 1] });
});

function validate(field) {
  const error = document.getElementById(field.id + "-error");
  const empty = field === username ? !field.value.trim() : !field.value;
  field.setAttribute("aria-invalid", String(empty));
  error.textContent = empty ? "Enter your " + field.id + "." : "";
  return !empty;
}

for (const field of [username, password]) {
  field.addEventListener("blur", () => validate(field));
  field.addEventListener("input", () => {
    feedback.textContent = "";
    if (field.getAttribute("aria-invalid") === "true") validate(field);
  });
  field.addEventListener("focus", () => {
    respond(field.previousElementSibling, { y: [2, 0], scale: [0.9, 1] });
  });
}

form.addEventListener("submit", event => {
  event.preventDefault();
  const invalid = [username, password].filter(field => !validate(field));
  if (invalid.length) {
    invalid[0].focus();
    respond(invalid[0].parentElement, { x: [0, -4, 4, 0] });
    return;
  }
  feedback.textContent = "Preview complete. Sign-in is disabled in this demo.";
  respond(feedback, { opacity: [0.2, 1], y: [4, 0] });
});

overlay.hidden = false;
reveal.hidden = false;
document.querySelector("#submit").disabled = false;
if (window.Motion) {
  Motion.press("button", button => {
    respond(button, { scale: 0.975 });
    return () => Motion.animate(button, { scale: 1 }, { duration: reduced.matches ? 0 : 0.18 });
  });
}
