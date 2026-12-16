const menuBtn = document.querySelector("#menu-btn");
const navbar = document.querySelector("#navbar");
const header = document.querySelector("#header");
const backToTop = document.querySelector("#backToTop");
const navLinks = document.querySelectorAll(".nav-link");
const sections = document.querySelectorAll("section[id]");

if (menuBtn && navbar) {
  menuBtn.addEventListener("click", () => {
    const icon = menuBtn.querySelector("i");
    navbar.classList.toggle("active");
    if (icon) {
      icon.classList.toggle("fa-bars");
      icon.classList.toggle("fa-times");
    }
  });
}

window.addEventListener("scroll", () => {
  if (navbar && menuBtn) {
    navbar.classList.remove("active");
    const icon = menuBtn.querySelector("i");
    if (icon) {
      icon.classList.add("fa-bars");
      icon.classList.remove("fa-times");
    }
  }

  if (header) {
    header.classList.toggle("scrolled", window.scrollY > 30);
  }

  if (backToTop) {
    backToTop.classList.toggle("visible", window.scrollY > 400);
  }

  // Active nav highlight
  let currentId = "";
  sections.forEach((sec) => {
    const top = window.scrollY;
    const offset = sec.offsetTop - 160;
    const height = sec.offsetHeight;
    if (top >= offset && top < offset + height) {
      currentId = sec.getAttribute("id") || "";
    }
  });

  navLinks.forEach((link) => {
    link.classList.remove("active");
    if (currentId && link.getAttribute("href") === `#${currentId}`) {
      link.classList.add("active");
    }
  });
});

if (backToTop) {
  backToTop.addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
}

// Smooth reveal on scroll
const revealEls = document.querySelectorAll(".reveal");
if ("IntersectionObserver" in window) {
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("revealed");
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.12 }
  );
  revealEls.forEach((el) => observer.observe(el));
} else {
  revealEls.forEach((el) => el.classList.add("revealed"));
}
