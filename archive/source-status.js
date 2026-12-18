(() => {
    const notice = document.createElement('p');
    notice.hidden = true;
    notice.setAttribute('role', 'status');
    notice.style.cssText = 'margin:12px auto;padding:12px 20px;max-width:1200px;background:#fff7df;color:#554318;';
    document.querySelector('header').after(notice);

    fetch('data/source-status.json')
        .then(response => response.ok ? response.json() : null)
        .then(status => {
            if (!status || status.available !== false) return;
            let message = 'Official source temporarily unavailable. Showing archived circulars.';
            if (status.last_metadata_refresh) {
                const date = new Date(status.last_metadata_refresh);
                if (!Number.isNaN(date.getTime())) {
                    message += ` Last successful metadata refresh: ${date.toLocaleDateString('en-IN')}.`;
                }
            }
            notice.textContent = message;
            notice.hidden = false;
        })
        .catch(error => console.warn('Unable to load source status', error));
})();
