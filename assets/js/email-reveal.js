// Clicking the navbar email icon shows the address in a small popover (with a
// copy button) instead of opening a mail client via mailto:. The address is
// still read from the obfuscated mailto: href, so it never appears in plain
// text in the HTML. Without JS the link keeps working as a normal mailto:.
(() => {
  const link = document.querySelector('.navbar-brand.social a[href^="mailto:"]');
  if (!link) return;

  let address;
  try {
    address = decodeURIComponent(link.getAttribute("href").slice("mailto:".length).split("?")[0]);
  } catch (e) {
    return;
  }
  if (!address) return;

  const wrapper = document.createElement("span");
  wrapper.className = "email-reveal";
  link.parentNode.insertBefore(wrapper, link);
  wrapper.appendChild(link);

  const popover = document.createElement("span");
  popover.className = "email-reveal-popover";
  popover.id = "email-reveal-popover";
  popover.setAttribute("role", "dialog");
  popover.setAttribute("aria-label", "Email address");
  popover.hidden = true;

  const text = document.createElement("span");
  text.className = "email-reveal-address";
  text.textContent = address;

  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "email-reveal-copy";
  copy.setAttribute("aria-label", "Copy email address");
  copy.innerHTML = '<i class="fa-regular fa-copy" aria-hidden="true"></i>';

  popover.append(text, copy);
  wrapper.appendChild(popover);

  link.setAttribute("aria-haspopup", "dialog");
  link.setAttribute("aria-controls", popover.id);
  link.setAttribute("aria-expanded", "false");

  const open = () => {
    popover.hidden = false;
    link.setAttribute("aria-expanded", "true");
  };
  const close = () => {
    popover.hidden = true;
    link.setAttribute("aria-expanded", "false");
  };

  link.addEventListener("click", (event) => {
    event.preventDefault();
    if (popover.hidden) open();
    else close();
  });

  let resetTimer;
  const showCopied = () => {
    copy.classList.add("is-copied");
    copy.innerHTML = '<i class="fa-solid fa-check" aria-hidden="true"></i>';
    clearTimeout(resetTimer);
    resetTimer = setTimeout(() => {
      copy.classList.remove("is-copied");
      copy.innerHTML = '<i class="fa-regular fa-copy" aria-hidden="true"></i>';
    }, 1500);
  };

  const selectAddress = () => {
    const range = document.createRange();
    range.selectNodeContents(text);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
  };

  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(address);
      showCopied();
    } catch (e) {
      // Clipboard API unavailable (e.g. insecure context): select the text so
      // the visitor can copy it manually.
      selectAddress();
    }
  });

  document.addEventListener("click", (event) => {
    if (!popover.hidden && !wrapper.contains(event.target)) close();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !popover.hidden) {
      close();
      link.focus();
    }
  });
})();
