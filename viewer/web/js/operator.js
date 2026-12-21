/**
 * Texts for whoever runs the local viewer server (python -m lai_viewer serve): the commands that
 * list or build data. Readers of a static site never see them. The public preview
 * (python -m lai_viewer preview) ships viewer/preview/web/js/operator.js in place of this file,
 * with the same keys and no command.
 */
export const OPERATOR = {
  /** server mode, a catalog without data */
  noData: 'No data available. List the sources with “python -m lai_viewer list”.',
  /** the data set a page without a link opens on the local server (a static export names its own,
   *  catalog default_item): ECOSENSE LT11 on 20 September 2024 */
  defaultItem: 'eco-LT11-2024-09-20',
  /** a catalog whose data sets are all not prepared (the viewer shows prepared data only) */
  noneReady: 'No data set is prepared. Prepare them with “python -m lai_viewer prepare '
    + '<id or pattern>”, then reload the page.',
  /** a ready data set that lacks models of the shown series (Models panel, a sentence) */
  rebuildStale: 'Rebuild it with “python -m lai_viewer prepare --stale”.',
  /** the same for the picker's badge title (a clause) */
  rebuildStaleClause: ': rebuild it with “python -m lai_viewer prepare --stale”',
};
