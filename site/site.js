const copyButton = document.querySelector("#copy-command");
const command = document.querySelector("#install-command");
const status = document.querySelector("#copy-status");

if (navigator.clipboard?.writeText) {
  copyButton.hidden = false;
  copyButton.addEventListener("click", async () => {
    status.hidden = false;
    try {
      await navigator.clipboard.writeText(command.textContent);
      status.textContent = "コマンドをコピーしました。";
    } catch {
      status.textContent = "コマンドを選択してコピーしてください。";
    }
  });
}
