// Where to open an official PDF. The retired site's addresses
// (www.epfindia.gov.in/site_docs/...) now return 404. scripts/resolve_pdf_links.py
// and scripts/recover_official_urls.py record, in pdf-links-data.js, the current file that
// matched the old one: a path on the CDN, or a full address on the site's own host; the rest open the Internet Archive's copy, if it has one.
(function () {
    const data = window.PDF_LINKS || { old_prefix: '', new_prefix: '', links: {} };
    const OLD_HOSTS = /^https?:\/\/(?:www\.)?(?:epfindia|epfo)\.gov\.in\/site_docs\/PDFs\/Circulars\//i;

    window.officialPdf = function officialPdf(url) {
        if (!url) return { href: '', kind: 'none', note: '' };
        if (!OLD_HOSTS.test(url)) {
            return { href: url, kind: 'current', note: 'Official PDF' };
        }
        const path = url.replace(OLD_HOSTS, '');
        const moved = data.links[path];
        if (moved) {
            return { href: moved.startsWith('https://') ? moved : data.new_prefix + moved, kind: 'current', note: 'Official PDF on the current EPFO site' };
        }
        return {
            href: 'https://web.archive.org/web/' + url,
            kind: 'archived',
            note: 'The retired EPFO address no longer works and the current site has no matching file. '
                + 'This opens the Internet Archive copy, if one was saved.',
        };
    };
})();
